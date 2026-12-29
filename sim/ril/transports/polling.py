"""One nonblocking exchange at a time for a UI-owned event loop."""

from __future__ import annotations

import errno
import select
import socket
import struct
from time import monotonic

from ..contracts import MAX_BYTES, VERSION, Error, names
from ..requests import advanced, subscription
from . import loopback
from .framing import decode, encode


class PollingClient:
    """No worker thread and no waiting on the renderer's main thread."""

    def __init__(self, invitation, objects, *, docking=False, velocity=False):
        self.path, self._token = loopback.address(invitation)
        self._tcp = isinstance(self.path, tuple)
        self.objects = names(objects)
        self.channels = ["pose"]
        if docking:
            self.channels.append("docking")
        if velocity:
            self.channels.append("velocity")
        self.capabilities = None
        self._request = dict(op="hello", version=VERSION)
        self._sock = None
        self._next = 0.
        self._prefetch_error = None
        self._deferred = False
        self._pending_proof = False
        self._last_poll = None
        self.closed = False
        self.last_contact = None

    def _begin(self, now):
        self._deadline = now + 2.
        self._next = now + .001
        self._data = bytearray()
        self._auth = loopback.Exchange(self._token) if self._tcp else None
        self._pending_proof = self._tcp
        self._proof_until = now + .2
        self._refreshed = False
        self._out = self._auth.hello if self._tcp else encode(dict(self._request, token=self._token))
        self._sock = socket.socket(socket.AF_INET if self._tcp else socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.setblocking(False)
        code = self._sock.connect_ex(self.path)
        if code not in (0, errno.EINPROGRESS, errno.EALREADY, errno.EWOULDBLOCK, getattr(errno, "WSAEWOULDBLOCK", 10035)):
            raise Error("endpoint_unavailable")
        self._connecting = bool(code)

    def _flush(self):
        if self._connecting:
            _, ready, failed = select.select([], [self._sock], [self._sock], 0)
            if failed:
                raise Error("connect_failed")
            if not ready:
                return None
            if self._sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR):
                raise Error("connect_failed")
            self._connecting = False
        if self._out:
            self._out = self._out[self._sock.send(self._out):]
            if self._out:
                return None
        return True

    def _advance(self):
        if not self._flush():
            return None
        data = self._sock.recv(65536)
        if not data:
            raise Error("disconnected")
        self._data.extend(data)
        if self._pending_proof:
            if len(self._data) < 2 * loopback.SIZE:
                return None
            self._out = self._auth.request(bytes(self._data), encode(self._request))
            self._data.clear()
            self._pending_proof = False
            self._flush()
            return None
        if len(self._data) < 4:
            return None
        length, = struct.unpack_from("!I", self._data)
        expected = 4 + length + (loopback.SIZE if self._tcp else 0)
        if not 0 < length <= MAX_BYTES or len(self._data) > expected:
            raise Error("invalid_length")
        if len(self._data) == expected:
            if self._tcp:
                return self._auth.result(bytes(self._data))
            return decode(self._data[4:])
        return None

    def _prefetch(self, now, *, confirmed):
        try:
            self._begin(now)
            self._flush()
        except BlockingIOError:
            pass
        except (Error, OSError) as exc:
            if not confirmed:
                raise
            # Deliver confirmed events before reporting a speculative failure.
            self._prefetch_error = exc.with_traceback(None)

    def prefetch(self):
        """Start a deferred pose read once, without receiving or waiting."""
        if self._deferred and not self.closed:
            self._deferred = False
            now = monotonic()
            if now >= self._next:
                self._prefetch(now, confirmed=True)

    def poll(self, *, defer_prefetch=False):
        """Advance one exchange. A missed draw never stalls timer-driven reads."""
        self._deferred = False
        if self.closed:
            raise Error("client_closed")
        try:
            if self._prefetch_error is not None:
                error, self._prefetch_error = self._prefetch_error, None
                raise error
            now = monotonic()
            previous, self._last_poll = self._last_poll, now
            if self._sock is None:
                if now < self._next:
                    return None
                self._begin(now)
                if self._tcp:
                    # Only send a challenge on this redraw. The application can
                    # pause here without leaving an authenticated read in flight.
                    try:
                        self._flush()
                    except BlockingIOError:
                        pass
                    return None
            if self._pending_proof and now >= self._proof_until and not self._refreshed:
                # A joined display may have stopped polling for longer than the
                # server's challenge window. Discard only an unsent read. Preserve
                # the cursor, bound refresh to one and never replay a request.
                paused = self.capabilities is not None and previous is not None and now - previous >= .2
                deadline = self._deadline
                self._sock.close()
                self._begin(now)
                self._refreshed = True
                if not paused:
                    self._deadline = deadline
            if now >= self._deadline:
                raise Error("observer_timeout")
            try:
                response = self._advance()
            except BlockingIOError:
                return None
            if response is None:
                return None
            self._sock.close()
            self._sock = None
            self.last_contact = now
            if "error" in response:
                raise Error(response["error"])
            update = response["result"]
            if self.capabilities is None:
                self._request = subscription(update, self.objects, self.channels)
                self.capabilities = update
                return None
            if update is not None:
                self._request = advanced(self._request, update)
            # Never leave a speculative read after a baseline or terminal.
            # Only Unix pose reads can shift to after drawing. Loopback has
            # its own challenge deadline and empty responses need no redraw.
            if update is None or update["kind"] == "pose":
                if defer_prefetch and update is not None and not self._tcp:
                    self._deferred = True
                elif now >= self._next:
                    self._prefetch(now, confirmed=update is not None)
            return update
        except BaseException:
            self.close()
            raise

    def close(self):
        self.closed = True
        self._token = ""
        self._auth = None
        if self._sock is not None:
            self._sock.close()
            self._sock = None
