"""API-key auth (SPEC.md 7.1). Single static key — this is a single-user, LAN-accessible
deployment, not multi-tenant, so one shared bearer token is sufficient.
"""
from __future__ import annotations

from fastapi import Depends, HTTPException, WebSocket, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.config import get_secrets

# A registered HTTPBearer security scheme (rather than a bare Header dependency)
# is what makes Swagger UI show a proper page-level "Authorize" button — paste
# the key once and it's applied to every "Try it out" call, instead of having
# to retype the raw `Bearer <key>` header on each endpoint individually.
bearer_scheme = HTTPBearer(auto_error=False)


def _expected_key() -> str:
    key = get_secrets().api_key
    if not key:
        # Fail closed: an unconfigured deployment must not silently accept all requests.
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "API key not configured in OS keyring (service=skyler, key=api_key)",
        )
    return key


async def require_api_key(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> None:
    expected = _expected_key()
    if credentials is None or credentials.credentials != expected:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing API key")


async def require_api_key_ws(websocket: WebSocket) -> bool:
    """Validate the API key before accepting the WebSocket upgrade.

    Accepts the key via `Authorization: Bearer <key>` header or `?api_key=` query
    param, since not all WebSocket clients (including the voice daemon) can set
    custom headers easily. Returns False (and the caller must close the socket)
    on failure rather than raising, since the handshake hasn't been accepted yet.
    """
    expected = _expected_key()
    header = websocket.headers.get("authorization")
    if header == f"Bearer {expected}":
        return True
    query_key = websocket.query_params.get("api_key")
    return query_key == expected
