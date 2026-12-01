"""
HTTP-level protections and response handling shared by every route.

    cross-site requests   a state-changing /api/ request that a browser says comes from
                          another site is refused (403). Together with SameSite=Lax cookies
                          this is the CSRF protection; no tokens needed, because every
                          state change goes through fetch() on the app's own page.
    response headers      no framing, no MIME sniffing, a Content-Security-Policy, and no
                          caching of API responses (they hold resumes and answers).
    rate limits           `limited(name, limit, window)`, counted in the live store so all
                          workers share it. Login has its own lockout (account_routes.py).
    errors                unknown URLs, wrong methods and crashes under /api/ answer JSON
                          with a fixed message. Exception text is logged, never returned.
    compression           HTML and JSON over 1 KB are gzipped (index.html 430 KB -> about 100 KB).

Settings (environment variables):
    CAP_SECURE_COOKIES=1  cookies over HTTPS only (set it when served over HTTPS)
    CAP_TRUST_PROXY=1     behind one reverse proxy: take the client address, host and
                          scheme from its X-Forwarded-* headers. Without this every client
                          behind the proxy shares one address, so the per-address login
                          lockout would lock out everybody. Never set it without a proxy:
                          clients could then choose their own address.
"""

from __future__ import annotations

import gzip
import logging
import os
from urllib.parse import urlsplit

from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

logger = logging.getLogger(__name__)

_UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}

# The page is one file with inline script and onclick handlers, so 'unsafe-inline' has to
# stay; what this still stops is loading code from, sending data to, or being framed by any
# other site. jsdelivr and the blob:/wasm sources are MediaPipe's (local first, see
# _MP_SOURCES in index.html).
CONTENT_SECURITY_POLICY = "; ".join((
    "default-src 'self'",
    "script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval' blob: https://cdn.jsdelivr.net",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:",
    "media-src 'self' blob:",
    "font-src 'self' data:",
    "worker-src 'self' blob:",
    "connect-src 'self' blob: data: https://cdn.jsdelivr.net",
    "object-src 'none'",
    "base-uri 'self'",
    "form-action 'self'",
    "frame-ancestors 'none'",
))

_HEADERS = {
    "Content-Security-Policy": CONTENT_SECURITY_POLICY,
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "same-origin",
    "Permissions-Policy": "camera=(self), microphone=(self), fullscreen=(self), geolocation=(), payment=()",
}

# Versioned third-party files and the face model never change under the same name.
_LONG_CACHE_PREFIXES = ("/static/vendor/", "/static/models/")
_LONG_CACHE = "public, max-age=2592000"

_GZIP_TYPES = {"text/html", "application/json"}
_GZIP_MIN_BYTES = 1024


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


# ── Rate limits ─────────────────────────────────────────────────────────────

def client_address() -> str:
    return request.remote_addr or "unknown"


def limited(name: str, limit: int, window_seconds: int, who: str | None = None) -> bool:
    """Count one use of `name` by `who` (default: the client's address) and say whether it
    is over the limit. Fixed window: the count restarts `window_seconds` after its first use."""
    import time

    from live_store import get_store
    store, key = get_store(), f"rate:{name}:{who or client_address()}"
    now = time.time()
    with store.lock(key):
        record = store.get(key)
        if record is None or record["until"] <= now:
            record = {"count": 0, "until": now + window_seconds}
        record["count"] += 1
        store.put(key, record, ttl=max(1, int(record["until"] - now) + 1))
    return record["count"] > limit


def too_many(message: str = "Too many requests. Please wait a few minutes and try again."):
    return jsonify({"error": message}), 429


# ── Cross-site requests ─────────────────────────────────────────────────────

def _cross_site() -> bool:
    """True when the browser reports that another site made this request. Non-browser
    clients send neither header and are not affected (they carry no ambient cookies)."""
    fetch_site = request.headers.get("Sec-Fetch-Site")
    if fetch_site is not None:
        return fetch_site == "cross-site"
    origin = request.headers.get("Origin")
    if origin is None:
        return False
    return origin == "null" or urlsplit(origin).netloc != request.host


# ── Wiring ──────────────────────────────────────────────────────────────────

def _api_error(message: str, status: int):
    return jsonify({"error": message}), status


def _compress(response):
    if (response.direct_passthrough or response.status_code != 200
            or response.mimetype not in _GZIP_TYPES or "Content-Encoding" in response.headers
            or "gzip" not in request.headers.get("Accept-Encoding", "").lower()):
        return response
    body = response.get_data()
    if len(body) < _GZIP_MIN_BYTES:
        return response
    response.set_data(gzip.compress(body, compresslevel=5))
    response.headers["Content-Encoding"] = "gzip"
    response.headers.add("Vary", "Accept-Encoding")
    return response


def init_security(app: Flask) -> None:
    app.config.setdefault("SESSION_COOKIE_HTTPONLY", True)
    app.config.setdefault("REMEMBER_COOKIE_HTTPONLY", True)
    if _flag("CAP_SECURE_COOKIES"):
        app.config["SESSION_COOKIE_SECURE"] = True
        app.config["REMEMBER_COOKIE_SECURE"] = True
    if _flag("CAP_TRUST_PROXY"):
        from werkzeug.middleware.proxy_fix import ProxyFix
        app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

    @app.before_request
    def _refuse_cross_site_changes():
        if request.method in _UNSAFE_METHODS and request.path.startswith("/api/") and _cross_site():
            logger.warning("Refused a cross-site %s %s", request.method, request.path)
            return _api_error("This request came from another site.", 403)

    @app.after_request
    def _finish_response(response):
        for name, value in _HEADERS.items():
            response.headers.setdefault(name, value)
        if app.config.get("SESSION_COOKIE_SECURE"):
            response.headers.setdefault("Strict-Transport-Security", "max-age=31536000")
        if request.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        elif request.path.startswith(_LONG_CACHE_PREFIXES) and response.status_code in (200, 206, 304):
            response.headers["Cache-Control"] = _LONG_CACHE
        return _compress(response)

    @app.errorhandler(HTTPException)
    def _http_error(error):
        if not request.path.startswith("/api/"):
            return error
        messages = {400: "The request couldn't be read.", 404: "Not found.", 405: "Method not allowed.",
                    415: "Send the request as JSON."}
        return _api_error(messages.get(error.code, error.name), error.code or 500)

    @app.errorhandler(Exception)
    def _crash(error):
        logger.exception("Unhandled error in %s %s", request.method, request.path)
        _roll_back()
        if request.path.startswith("/api/"):
            return _api_error("Something went wrong on the server. Please try again.", 500)
        return "Something went wrong on the server.", 500


def _roll_back() -> None:
    try:
        from database import db
        db.session.rollback()
    except Exception:      # no database on this app, or already closed
        pass
