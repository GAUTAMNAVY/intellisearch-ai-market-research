"""
CSRF protection — double-submit cookie pattern.

For every state-changing request (POST/PUT/PATCH/DELETE) that originates from
a browser (identified by the presence of the access_token cookie), require:

    X-CSRF-Token: <value>

...where <value> equals the csrf_token cookie set at login time. The cookie
is readable from JS (httpOnly=False on purpose) so the SPA can echo it back.

Exemptions:
    * Login + register endpoints (no session yet)
    * Pure API clients using Bearer auth (no cookie → no CSRF needed; CSRF only
      attacks ambient credentials)
    * Read-only methods (GET, HEAD, OPTIONS)

Configured via settings.CSRF_COOKIE_NAME / settings.CSRF_HEADER_NAME.
"""

from __future__ import annotations

import secrets

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

from app.config import settings

# Endpoints that don't require CSRF (no session exists yet, or are public).
CSRF_EXEMPT_PATHS = {
    "/api/v1/auth/login",
    "/api/v1/auth/register",
    "/api/v1/auth/csrf",       # endpoint that issues a CSRF token pre-login
    "/health",
    "/health/ready",
    "/docs",
    "/redoc",
    "/openapi.json",
}

SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


class CsrfMiddleware(BaseHTTPMiddleware):
    """Enforce double-submit CSRF token on state-changing cookie-auth requests."""

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    async def dispatch(self, request: Request, call_next):
        # Safe methods bypass entirely
        if request.method in SAFE_METHODS:
            return await call_next(request)

        # Exempt paths
        if request.url.path in CSRF_EXEMPT_PATHS:
            return await call_next(request)

        # If no auth cookie is present, the request isn't using cookie auth
        # (it's either anonymous or using Bearer header) — CSRF doesn't apply.
        cookie_token = request.cookies.get(settings.COOKIE_NAME)
        if not cookie_token:
            return await call_next(request)

        # Cookie auth in use → require matching CSRF
        csrf_cookie = request.cookies.get(settings.CSRF_COOKIE_NAME)
        csrf_header = request.headers.get(settings.CSRF_HEADER_NAME)

        if not csrf_cookie or not csrf_header:
            return JSONResponse(
                status_code=403,
                content={"detail": f"Missing {settings.CSRF_HEADER_NAME} header"},
            )

        # Constant-time compare to avoid timing attacks
        if not secrets.compare_digest(csrf_cookie, csrf_header):
            return JSONResponse(
                status_code=403,
                content={"detail": "CSRF token mismatch"},
            )

        return await call_next(request)
