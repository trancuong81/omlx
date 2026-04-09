# Security Policy

## Supported Versions

| Version | Supported |
|---------|-----------|
| 0.3.x   | Yes (current development) |
| < 0.3   | No |

## Reporting a Vulnerability

If you discover a security vulnerability in oMLX, please report it responsibly:

1. **Do NOT open a public GitHub issue** for security vulnerabilities.
2. Use [GitHub's private vulnerability reporting](https://github.com/omlx-project/omlx/security/advisories/new) if available, or email the maintainers directly.
3. Include a description, reproduction steps, and potential impact.
4. You should receive a response within 7 days.

## Network Deployment Guidance

oMLX is designed primarily as a **localhost inference server** for personal use on Apple Silicon Macs. If you expose it on a network, be aware of these considerations:

### Required for Network Exposure

- **Set a strong API key**: Use at least 16 characters with high entropy. The API key protects all inference endpoints.
- **Configure CORS origins**: In your settings, explicitly set `cors_origins` to only the origins that need access (e.g., `["https://your-app.example.com"]`). Do not use `["*"]`.
- **Use HTTPS**: Place oMLX behind a reverse proxy (nginx, Caddy) with TLS termination. The built-in server does not support TLS.

### Architecture Notes

- **Authentication**: Session-based with signed tokens (itsdangerous). Rate-limited login (5 attempts per 60 seconds per IP).
- **SSRF protection**: Image URL loading validates against private/internal IP ranges.
- **Admin panel**: Protected by session cookies with `samesite=lax`. CSP and X-Frame-Options headers prevent clickjacking.
- **No multi-tenancy**: oMLX is single-user. All authenticated users have the same access level.

## Security Features

- API key authentication for all inference endpoints
- SSRF validation on image URL loading (rejects private/loopback/link-local addresses)
- Rate limiting on admin login attempts
- Content Security Policy on admin pages
- EXIF data stripped from uploaded images
- Image size limits (pixel count and download size)
