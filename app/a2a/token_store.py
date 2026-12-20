"""In-memory store for access-token revocation (per process)."""

from __future__ import annotations

import threading
 


class A2ATokenStore:
    def __init__(self) -> None:
        self._revoked_jtis: set[str] = set()
        self._lock = threading.Lock()

    def revoke_jti(self, jti: str) -> None:
        with self._lock:
            self._revoked_jtis.add(jti)

    def is_revoked(self, jti: str) -> bool:
        with self._lock:
            return jti in self._revoked_jtis

    def clear(self) -> None:
        with self._lock:
            self._revoked_jtis.clear()


token_store = A2ATokenStore()