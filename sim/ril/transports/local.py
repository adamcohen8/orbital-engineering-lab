"""One request per connection. Slow, idle or disconnected clients never own a solver lock."""

from __future__ import annotations

import os
import secrets
import socket
import tempfile
import threading
from pathlib import Path

from ..contracts import Error
from . import loopback
from .framing import receive, send


def connection(invitation: str):
    path, token = loopback.address(invitation)
    tcp = isinstance(path, tuple)

    def exchange(request):
        with socket.socket(socket.AF_INET if tcp else socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            # A revoked loopback port can take seconds to refuse on Windows.
            # Bound only connection establishment, separately from a live exchange.
            sock.settimeout(.1 if tcp else 2)
            sock.connect(path)
            if tcp:
                sock.settimeout(2)
                response = loopback.Exchange(token).call(sock, request)
            else:
                send(sock, dict(request, token=token))
                response = receive(sock)
        if "error" in response:
            raise Error(response["error"])
        return response["result"]

    return exchange


TRANSPORT = "loopback" if os.name == "nt" else "unix"


class Endpoint:
    def __init__(self, read, *, directory=None):
        self._tcp = TRANSPORT == "loopback"
        if not self._tcp and (os.name != "posix" or not hasattr(socket, "AF_UNIX")):
            raise Error("local_transport_unavailable")
        self._read = read
        self._token = secrets.token_hex(32)
        self._stop = threading.Event()
        self._directory = None
        self._socket = socket.socket(socket.AF_INET if self._tcp else socket.AF_UNIX, socket.SOCK_STREAM)
        self._thread = threading.Thread(target=self._serve, name="oel-ril", daemon=True)
        try:
            if self._tcp:
                if os.name == "nt":
                    self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
                self._socket.bind((loopback.HOST, 0))
                self._path = loopback.PREFIX + str(self._socket.getsockname()[1])
            else:
                # Keep Unix socket paths short even with a long workspace TMPDIR.
                self._directory = tempfile.TemporaryDirectory(prefix="oel-", dir=directory or "/tmp")
                self._path = str(Path(self._directory.name) / "view")
                self._socket.bind(self._path)
            self._socket.listen(4)
            self._socket.settimeout(.05 if self._tcp else .2)
            self._thread.start()
        except BaseException:
            self._socket.close()
            if self._directory:
                self._directory.cleanup()
            raise

    @property
    def invitation(self):
        return self._path + "|" + self._token

    def _serve(self):
        while not self._stop.is_set():
            try:
                client, _ = self._socket.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            with client:
                client.settimeout(.25)
                try:
                    if self._tcp:
                        try:
                            loopback.respond(client, self._token, self._read)
                        except Error:
                            pass  # No response to an unauthenticated or malformed handshake.
                        continue
                    request = receive(client)
                    token = request.pop("token", None)
                    if not isinstance(token, str) or not token.isascii() or not secrets.compare_digest(
                        token, self._token
                    ):
                        raise Error("unauthorized")
                    send(client, {"result": self._read(request)})
                except Error as exc:
                    try:
                        send(client, {"error": str(exc)})
                    except OSError:
                        pass
                except (EOFError, OSError):
                    pass

    def close(self):
        self._stop.set()
        self._socket.close()
        self._thread.join(timeout=1)
        if self._directory:
            self._directory.cleanup()
