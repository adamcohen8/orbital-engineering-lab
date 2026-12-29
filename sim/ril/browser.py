"""One short-lived, read-only loopback display per explicitly granted client."""

from __future__ import annotations

import secrets
from contextlib import AbstractContextManager
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.resources import files
from threading import Event, Thread

from .contracts import Error
from .transports.framing import encode
from .views import PROFILE


class _LocalDisplay(AbstractContextManager):
    def __init__(self, page):
        self._page = files("examples.ril").joinpath(page).read_bytes()
        self._key = secrets.token_hex(32)
        self.ready = Event()
        self._server = HTTPServer(("127.0.0.1", 0), _Handler)
        self._server.monitor = self
        self.origin = f"http://127.0.0.1:{self._server.server_port}"
        self._thread = Thread(target=self._server.serve_forever, args=(.05,), daemon=True)
        self._thread.start()

    @property
    def url(self):
        """Pass directly to the intended local browser. Never record this URL."""
        return self.origin + "/#" + self._key

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()
        self._key = ""


class Monitor(_LocalDisplay):
    """Serve one fixed projection. No request can supply a grant, path or selection."""

    def __init__(self, client):
        caps = client.capabilities
        if (caps.get("profile") != PROFILE or caps["role"] not in ("pilot", "instructor")
                or len(caps["catalog"]) != 1 or "navigation" not in caps["channels"]
                or "docking" in caps["channels"]):
            raise Error("unsupported_browser_view")
        self._client = client.fork()
        self._latest = self._client.subscribe(objects=[caps["catalog"][0]["id"]], channels=caps["channels"])
        try:
            super().__init__("telemetry.html")
        except BaseException:
            self._client.close()
            raise

    def _read(self):
        item = self._client.poll()
        if item is not None:
            self._latest = item
        self.ready.set()
        return encode(dict(role=self._client.capabilities["role"], sample=self._latest))[4:]

    def __exit__(self, *exc):
        super().__exit__(*exc)
        self._client.close()


class BenchMonitor(_LocalDisplay):
    """Read the last portion of a fixed bench projection, including any gaps."""

    def __init__(self, observer):
        self._observer = observer
        super().__init__("bench.html")

    def _read(self):
        data = encode(self._observer.window())[4:]
        self.ready.set()
        return data


class _Handler(BaseHTTPRequestHandler):
    # A single bounded HTTP worker runs independently of the simulation.
    timeout = 1

    def log_message(self, *args):
        pass

    def _reply(self, status, content=b"", mime="text/plain"):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; connect-src 'self'; "
                         "style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(content)

    def _local(self):
        return self.headers.get_all("Host") == [self.server.monitor.origin[7:]]

    def do_GET(self):
        if not self._local() or self.path != "/":
            return self._reply(403)
        self._reply(200, self.server.monitor._page, "text/html")

    def do_POST(self):
        monitor = self.server.monitor
        auth = self.headers.get("Authorization", "")
        if (not self._local() or self.path != "/sample" or self.headers.get_all("Origin") != [monitor.origin]
                or not auth.isascii() or not secrets.compare_digest(auth, "Bearer " + monitor._key)
                or self.headers.get("Content-Length", "0") != "0" or "Transfer-Encoding" in self.headers):
            return self._reply(403)
        try:
            data = monitor._read()
        except (Error, OSError, EOFError):
            return self._reply(410)
        self._reply(200, data, "application/json")
