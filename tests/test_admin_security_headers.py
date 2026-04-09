# SPDX-License-Identifier: Apache-2.0
"""Tests for security headers on admin HTML responses."""

import pytest
from unittest.mock import patch, MagicMock
from fastapi import FastAPI
from fastapi.testclient import TestClient

from omlx.admin.routes import router, AdminSecurityHeadersMiddleware


@pytest.fixture
def app():
    """Create a test app with admin routes and security headers middleware."""
    app = FastAPI()
    app.include_router(router)
    app.add_middleware(AdminSecurityHeadersMiddleware)
    return app


@pytest.fixture
def client(app):
    return TestClient(app)


def test_login_page_has_security_headers(client):
    """Admin login page must include CSP and X-Frame-Options headers."""
    with patch("omlx.admin.routes._get_global_settings", return_value=None):
        response = client.get("/admin/")
        assert response.headers.get("X-Frame-Options") == "DENY"
        assert "default-src" in response.headers.get("Content-Security-Policy", "")
        assert response.headers.get("X-Content-Type-Options") == "nosniff"
