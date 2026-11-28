"""Fail-closed API authentication from SAFEWATCH_API_TOKENS JSON.

Expected value: [{"token":"<32+ chars>","subject":"operator-1","role":"viewer|operator|admin"}]
Keep tokens in the process environment/secret manager, never in source control.
"""
from __future__ import annotations

import hmac
import json
import os
import threading
import time
from collections import deque
from typing import Any

from fastapi import Depends, HTTPException, Request

_ALLOWED_ROLES = {"viewer", "operator", "admin"}
_ROLE_LEVEL = {"viewer": 1, "operator": 2, "admin": 3}
_RATE_LIMIT = 120
_RATE_WINDOW_SECONDS = 60.0
_RATE_LOCK = threading.Lock()
_RATE_BUCKETS: dict[str, deque[float]] = {}
_MAX_RATE_KEYS = 8192


def _configured_tokens() -> list[dict[str, str]]:
    raw = os.getenv("SAFEWATCH_API_TOKENS", "").strip()
    if not raw:
        return []
    try:
        entries: Any = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return []
    if not isinstance(entries, list):
        return []
    valid = []
    for item in entries:
        if not isinstance(item, dict):
            continue
        token = item.get("token")
        role = str(item.get("role", "")).lower()
        subject = item.get("subject")
        if isinstance(token, str) and len(token) >= 32 and role in _ALLOWED_ROLES and isinstance(subject, str) and subject:
            valid.append({"token": token, "role": role, "subject": subject})
    return valid


def _consume_rate(key: str) -> bool:
    now = time.monotonic()
    with _RATE_LOCK:
        bucket = _RATE_BUCKETS.get(key)
        if bucket is None:
            if len(_RATE_BUCKETS) >= _MAX_RATE_KEYS:
                _RATE_BUCKETS.pop(next(iter(_RATE_BUCKETS)))
            bucket = _RATE_BUCKETS[key] = deque()
        while bucket and now - bucket[0] > _RATE_WINDOW_SECONDS:
            bucket.popleft()
        if len(bucket) >= _RATE_LIMIT:
            return False
        bucket.append(now)
        return True


def authenticate_token(token: str | None, client_key: str = "unknown") -> dict[str, str] | None:
    entries = _configured_tokens()
    if not entries:
        return None
    if not isinstance(token, str):
        return None
    for entry in entries:
        if hmac.compare_digest(token, entry["token"]):
            if not _consume_rate(f"{client_key}:{entry['subject']}"):
                return None
            return {"subject": entry["subject"], "role": entry["role"]}
    return None


async def get_current_principal(request: Request) -> dict[str, str]:
    if not _configured_tokens():
        raise HTTPException(status_code=503, detail="API authentication is not configured")
    client_key = request.client.host if request.client else "unknown"
    if not _consume_rate(f"api-ip:{client_key}"):
        raise HTTPException(status_code=429, detail="Too many requests")
    authorization = request.headers.get("authorization", "")
    scheme, _, token = authorization.partition(" ")
    principal = authenticate_token(token if scheme.lower() == "bearer" else None,
                                   client_key)
    if principal is None:
        raise HTTPException(status_code=401, detail="Unauthorized", headers={"WWW-Authenticate": "Bearer"})
    return principal


def require_role(required_role: str = "viewer"):
    if required_role not in _ALLOWED_ROLES:
        raise ValueError(f"Unknown API role: {required_role}")

    async def dependency(principal: dict[str, str] = Depends(get_current_principal)):
        if _ROLE_LEVEL[principal["role"]] < _ROLE_LEVEL[required_role]:
            raise HTTPException(status_code=403, detail="Forbidden")
        return principal

    return dependency


def authenticate_websocket_token(token: str | None, client_key: str = "unknown") -> dict[str, str] | None:
    if not _configured_tokens():
        return None
    return authenticate_token(token, client_key)


def websocket_message_allowed(client_key: str) -> bool:
    return _consume_rate(f"ws-message:{client_key}")


def websocket_auth_allowed(client_key: str) -> bool:
    return _consume_rate(f"ws-auth:{client_key}")
