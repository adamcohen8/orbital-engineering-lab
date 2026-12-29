"""Read-only Python client for direct and attached views."""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Callable

from .contracts import VERSION, Error, Update
from .requests import advanced, subscription
from .views import PROFILE


@dataclass(frozen=True)
class Bookmark:
    """A reader-owned cursor and selection. Carries no authority."""

    session: str
    generation: str
    objects: tuple[str, ...]
    channels: tuple[str, ...]
    cursor: str
    every: int | None


class Client(AbstractContextManager):
    def __init__(self, exchange: Callable, *, version: str = VERSION):
        self._exchange = exchange
        self._request: dict | None = None
        self.capabilities = exchange(dict(op="hello", version=version))
        if self.capabilities.get("version") != VERSION:
            raise Error("incompatible_version")

    @classmethod
    def connect(cls, invitation: str, *, version: str = VERSION) -> Client:
        from .transports.local import connection

        return cls(connection(invitation), version=version)

    def bookmark(self) -> Bookmark:
        """Save this after processing the last successful sample."""
        if self._request is None:
            raise Error("subscription_required")
        r = self._request
        return Bookmark(r["session"], r["generation"], r["objects"], r["channels"], r["cursor"], r.get("every"))

    def resume(self, bookmark: Bookmark) -> Update | dict:
        if not isinstance(bookmark, Bookmark) or (bookmark.session, bookmark.generation) != (
                self.capabilities["session"], self.capabilities["generation"]):
            raise Error("stale_generation")
        return self.subscribe(objects=bookmark.objects, channels=bookmark.channels,
                              cursor=bookmark.cursor, every=bookmark.every)

    def fork(self) -> Client:
        """Another independent subscription under this same read grant."""
        if self._exchange is None:
            raise Error("client_closed")
        return Client(self._exchange)

    def subscribe(self, *, objects, channels=("pose",), cursor: str | None = None, every=None) -> Update | dict:
        """Read a baseline. View grants accept an independent minimum tick interval."""
        request = subscription(self.capabilities, objects, channels, cursor)
        if self.capabilities.get("profile") == PROFILE:
            interval = self.capabilities["minimum_ticks"] if every is None else every
            request.update(op="view", every=interval, revision=None)
        elif every is not None:
            raise Error("view_grant_required")
        return self._read(request)

    def _read(self, request):
        if self._exchange is None:
            raise Error("client_closed")
        data = self._exchange(request)
        if data is not None:
            self._request = advanced(request, data)
            if request["op"] == "view":
                self._request["revision"] = data["revision"]
        return data

    def poll(self) -> Update | dict | None:
        """Read once. An attached client performs one bounded local round trip."""
        if self._request is None:
            raise Error("subscription_required")
        return self._read(self._request)

    def close(self):
        self._exchange = None

    def __exit__(self, *exc):
        self.close()
