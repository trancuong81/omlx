# SPDX-License-Identifier: Apache-2.0
"""
Image processing utilities for VLM (Vision-Language Model) support.

This module provides functions for loading images from URLs/base64,
extracting images from OpenAI-format messages, and computing image
hashes for prefix cache deduplication.
"""

import base64
import http.client
import io
import ipaddress
import logging
import socket
import ssl
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from PIL import Image, ImageOps

# Guard against decompression bombs (e.g., small PNG decompressing to huge pixel buffer).
# Pillow's default is 178M pixels; we use half that as a safer limit for a server.
Image.MAX_IMAGE_PIXELS = 89_478_485

# Maximum download size for image URLs (20 MB)
_MAX_IMAGE_DOWNLOAD_BYTES = 20 * 1024 * 1024

# Per-image pixel limit (16M pixels ≈ 48MB RGB uncompressed).
# Prevents memory exhaustion from large images before model inference.
_MAX_PIXELS_PER_IMAGE = 16_000_000

logger = logging.getLogger(__name__)


def load_image(url_or_base64: str, _redirect_depth: int = 0) -> Image.Image:
    """
    Load an image from a URL or base64 data URI.

    Supports:
    - HTTP/HTTPS URLs: Downloads the image
    - Data URIs: "data:image/jpeg;base64,..." format

    Args:
        url_or_base64: Image URL or base64 data URI string

    Returns:
        PIL Image object

    Raises:
        ValueError: If the URL format is unsupported
        IOError: If the image cannot be loaded
    """
    if url_or_base64.startswith("data:"):
        # base64 data URI: "data:image/jpeg;base64,<data>"
        try:
            _, data_part = url_or_base64.split(",", 1)
        except ValueError:
            raise ValueError(f"Invalid data URI format: {url_or_base64[:50]}...")
        img_bytes = base64.b64decode(data_part)
        if len(img_bytes) > _MAX_IMAGE_DOWNLOAD_BYTES:
            raise ValueError(
                f"Base64 image data exceeds {_MAX_IMAGE_DOWNLOAD_BYTES // (1024*1024)}MB limit"
            )
        img = Image.open(io.BytesIO(img_bytes))
    elif url_or_base64.startswith(("http://", "https://")):
        parsed = urlparse(url_or_base64)
        hostname = parsed.hostname
        if not hostname:
            raise ValueError("Image URL has no hostname")

        # SSRF: resolve hostname and reject ALL private/internal IPs.
        # Checking every getaddrinfo result prevents bypass via multi-record DNS.
        try:
            results = socket.getaddrinfo(
                hostname, None, socket.AF_UNSPEC, socket.SOCK_STREAM
            )
        except socket.gaierror:
            raise ValueError(f"Cannot resolve image URL hostname: {hostname}")

        if not results:
            raise ValueError(f"Cannot resolve image URL hostname: {hostname}")

        for _family, _type, _proto, _canon, sockaddr in results:
            addr = ipaddress.ip_address(sockaddr[0])
            if (
                addr.is_private
                or addr.is_loopback
                or addr.is_link_local
                or addr.is_reserved
            ):
                raise ValueError(
                    f"Image URL resolves to private/internal address: {hostname}"
                )

        # Connect to the VALIDATED IP directly — prevents DNS rebinding TOCTOU.
        # Using http.client with a pre-connected socket ensures the OS does not
        # re-resolve the hostname.
        family, _type, _proto, _canon, sockaddr = results[0]
        validated_ip = sockaddr[0]
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        try:
            sock = socket.socket(family, socket.SOCK_STREAM)
            sock.settimeout(30)
            sock.connect((validated_ip, port))

            if parsed.scheme == "https":
                ctx = ssl.create_default_context()
                sock = ctx.wrap_socket(sock, server_hostname=hostname)

            conn = (
                http.client.HTTPSConnection(hostname, port)
                if parsed.scheme == "https"
                else http.client.HTTPConnection(hostname, port)
            )
            conn.sock = sock
            conn.request(
                "GET", path, headers={"Host": parsed.netloc or hostname}
            )
            response = conn.getresponse()

            if response.status >= 400:
                raise ValueError(
                    f"Image URL returned HTTP {response.status}: {hostname}"
                )

            # Follow one redirect with SSRF re-validation
            if response.status in (301, 302, 303, 307, 308):
                redirect_url = response.getheader("Location")
                conn.close()
                if _redirect_depth >= 5:
                    raise ValueError(f"Too many redirects (max 5) loading image from {hostname}")
                if redirect_url:
                    # Recursive call validates the redirect target
                    return load_image(redirect_url, _redirect_depth=_redirect_depth + 1)
                raise ValueError(f"Redirect with no Location header from {hostname}")

            img_bytes = response.read(_MAX_IMAGE_DOWNLOAD_BYTES + 1)
            if len(img_bytes) > _MAX_IMAGE_DOWNLOAD_BYTES:
                raise ValueError(
                    f"Image download exceeds "
                    f"{_MAX_IMAGE_DOWNLOAD_BYTES // (1024 * 1024)}MB limit"
                )
            conn.close()
        except (socket.timeout, OSError) as exc:
            raise ValueError(f"Failed to fetch image from {hostname}: {exc}")

        img = Image.open(io.BytesIO(img_bytes))
    else:
        raise ValueError(
            f"Local file path loading is disabled for security. "
            f"Use data: URIs or http(s):// URLs. Got: {url_or_base64[:80]}"
        )

    # Enforce per-image pixel limit
    pixel_count = img.size[0] * img.size[1]
    if pixel_count > _MAX_PIXELS_PER_IMAGE:
        raise ValueError(
            f"Image exceeds per-image pixel limit: {pixel_count:,} pixels "
            f"({img.size[0]}x{img.size[1]}), max {_MAX_PIXELS_PER_IMAGE:,}"
        )

    # Apply EXIF orientation (phone photos etc.) before processing.
    # Matches mlx-vlm's load_image which calls ImageOps.exif_transpose().
    img = ImageOps.exif_transpose(img)
    # Ensure RGB format (RGBA/P/L etc. cause broadcast errors in vision processors)
    return img.convert("RGB")


async def async_load_image(url_or_base64: str) -> Image.Image:
    """Async wrapper for load_image — offloads blocking I/O to a thread."""
    import asyncio

    return await asyncio.to_thread(load_image, url_or_base64)


def extract_images_from_messages(
    messages: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Image.Image]]:
    """
    Extract images from OpenAI-format messages.

    Processes messages containing content arrays with image_url parts,
    loads the images, and returns cleaned text-only messages alongside
    the loaded images.

    Args:
        messages: List of OpenAI-format chat messages. Each message may have
            content as a string or a list of content parts (text/image_url).

    Returns:
        Tuple of (text_messages, images):
        - text_messages: Messages with image parts removed, text parts joined
        - images: List of loaded PIL Image objects in order of appearance
    """
    text_messages = []
    images = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if not isinstance(content, list):
            # Simple string content — pass through
            text_messages.append({"role": role, "content": content or ""})
            # Preserve extra fields (tool_calls, tool_call_id, etc.)
            for key in msg:
                if key not in ("role", "content"):
                    text_messages[-1][key] = msg[key]
            continue

        # Content array with text and/or image_url parts
        text_parts = []
        for part in content:
            if isinstance(part, dict):
                part_type = part.get("type")
            else:
                # Pydantic model (ContentPart)
                part_type = getattr(part, "type", None)

            if part_type == "text":
                text = part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
                if text:
                    text_parts.append(text)

            elif part_type in ("image_url", "input_image"):
                # OpenAI chat format: {"type":"image_url","image_url":{"url":"..."}}
                # Responses-style format: {"type":"input_image","image_url":"..."}
                image_url_obj = (
                    part.get("image_url") if isinstance(part, dict)
                    else getattr(part, "image_url", None)
                )
                if image_url_obj is None and isinstance(part, dict):
                    image_url_obj = part.get("input_image")

                url = None
                if isinstance(image_url_obj, str):
                    url = image_url_obj
                elif isinstance(image_url_obj, dict):
                    url = image_url_obj.get("url")
                elif image_url_obj is not None:
                    url = getattr(image_url_obj, "url", None)

                if url:
                    try:
                        img = load_image(url)
                        images.append(img)
                    except Exception as e:
                        logger.warning(f"Failed to load image: {e}")

        new_msg = {"role": role, "content": "\n".join(text_parts) if text_parts else ""}
        # Preserve extra fields
        for key in msg:
            if key not in ("role", "content"):
                new_msg[key] = msg[key]
        text_messages.append(new_msg)

    return text_messages, images


async def async_extract_images_from_messages(
    messages: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Image.Image]]:
    """
    Async version of extract_images_from_messages.

    Extracts image URLs/base64 strings from messages, loads all images
    concurrently using async I/O, and returns text-only messages alongside
    loaded images. This avoids blocking the MLX executor with network I/O.

    Args:
        messages: List of OpenAI-format chat messages.

    Returns:
        Tuple of (text_messages, images):
        - text_messages: Messages with image parts removed, text parts joined
        - images: List of loaded PIL Image objects in order of appearance
    """
    import asyncio

    text_messages = []
    image_refs: List[str] = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if not isinstance(content, list):
            # Simple string content — pass through
            text_messages.append({"role": role, "content": content or ""})
            # Preserve extra fields (tool_calls, tool_call_id, etc.)
            for key in msg:
                if key not in ("role", "content"):
                    text_messages[-1][key] = msg[key]
            continue

        # Content array with text and/or image_url parts
        text_parts: List[str] = []
        for part in content:
            if isinstance(part, dict):
                part_type = part.get("type")
            else:
                # Pydantic model (ContentPart)
                part_type = getattr(part, "type", None)

            if part_type == "text":
                text = (
                    part.get("text")
                    if isinstance(part, dict)
                    else getattr(part, "text", None)
                )
                if text:
                    text_parts.append(text)

            elif part_type in ("image_url", "input_image"):
                # OpenAI chat format: {"type":"image_url","image_url":{"url":"..."}}
                # Responses-style format: {"type":"input_image","image_url":"..."}
                image_url_obj = (
                    part.get("image_url")
                    if isinstance(part, dict)
                    else getattr(part, "image_url", None)
                )
                if image_url_obj is None and isinstance(part, dict):
                    image_url_obj = part.get("input_image")

                url = None
                if isinstance(image_url_obj, str):
                    url = image_url_obj
                elif isinstance(image_url_obj, dict):
                    url = image_url_obj.get("url")
                elif image_url_obj is not None:
                    url = getattr(image_url_obj, "url", None)

                if url:
                    image_refs.append(url)

        new_msg = {"role": role, "content": "\n".join(text_parts) if text_parts else ""}
        # Preserve extra fields
        for key in msg:
            if key not in ("role", "content"):
                new_msg[key] = msg[key]
        text_messages.append(new_msg)

    # Load all images concurrently
    if image_refs:
        results = await asyncio.gather(
            *(async_load_image(ref) for ref in image_refs),
            return_exceptions=True,
        )
        images = []
        for i, result in enumerate(results):
            if isinstance(result, BaseException):
                logger.warning(f"Failed to load image {i}: {result}")
            else:
                images.append(result)
    else:
        images = []

    return text_messages, images


def compute_image_hash(images: List[Image.Image]) -> Optional[str]:
    """
    Compute an xxh64 hash from a list of images for prefix cache deduplication.

    Uses image size and raw pixel data to produce a deterministic hash.
    xxh64 is ~10x faster than SHA256 on large data, which matters for
    multi-megabyte pixel buffers in VLM requests.

    Returns None if images list is empty.

    Args:
        images: List of PIL Image objects

    Returns:
        Hex-encoded xxh64 hash string, or None if no images
    """
    if not images:
        return None

    import xxhash
    hasher = xxhash.xxh64()
    for img in images:
        hasher.update(f"{img.size[0]}x{img.size[1]}".encode())
        rgb_img = img.convert("RGB")
        # Hash in horizontal strips to avoid materializing the full
        # uncompressed pixel buffer (~48MB for 16MP images).
        w = rgb_img.width
        chunk_rows = max(1, min(256, rgb_img.height))
        for y in range(0, rgb_img.height, chunk_rows):
            strip = rgb_img.crop((0, y, w, min(y + chunk_rows, rgb_img.height)))
            hasher.update(strip.tobytes())

    return hasher.hexdigest()


def compute_per_image_hashes(images: List[Image.Image]) -> List[str]:
    """Compute individual SHA256 hashes for each image.

    Returns a list of hex-encoded hash strings, one per image.
    """
    hashes = []
    for img in images:
        hasher = hashlib.sha256()
        hasher.update(f"{img.size[0]}x{img.size[1]}".encode())
        rgb_img = img.convert("RGB")
        hasher.update(rgb_img.tobytes())
        hashes.append(hasher.hexdigest())
    return hashes
