"""One authenticated local exchange per connection. No DNS, remote addresses or pickle."""

from __future__ import annotations

import hmac
import os
import secrets
import struct
from time import monotonic

from ..contracts import MAX_BYTES, Error
from .framing import _exact, decode, encode

HOST = "127.0.0.1"
PREFIX = "oel-local-v1:"
SIZE = 32


def address(invitation):
    path, sep, token = invitation.rpartition("|")
    if not sep or not token:
        raise Error("invalid_invitation")
    if path.startswith(PREFIX):
        port = path[len(PREFIX):]
        if (not port.isascii() or not port.isdecimal() or len(port) > 5 or not 0 < int(port) <= 65535
                or len(token) != 64 or any(c not in "0123456789abcdef" for c in token)):
            raise Error("invalid_invitation")
        return (HOST, int(port)), token
    if os.name != "posix" or not os.path.isabs(path):
        raise Error("invalid_invitation")
    return path, token


def _tag(token, label, nonce, message=b""):
    return hmac.digest(bytes.fromhex(token), label + nonce + message, "sha256")


def _verify(expected, actual):
    if not hmac.compare_digest(expected, actual):
        raise Error("unauthorized")


def _length(header):
    size, = struct.unpack("!I", header)
    if not 0 < size <= MAX_BYTES:
        raise Error("invalid_length")
    return size


class Exchange:
    """Shared blocking and polling client. Authenticate the endpoint before sending input."""

    def __init__(self, token):
        self.token = token
        self.hello = secrets.token_bytes(SIZE)

    def request(self, proof, packet):
        if len(proof) != 2 * SIZE:
            raise Error("unauthorized")
        self.nonce = self.hello + proof[:SIZE]
        _verify(_tag(self.token, b"server", self.nonce), proof[SIZE:])
        return packet + _tag(self.token, b"request", self.nonce, packet)

    def result(self, packet):
        body = packet[:-SIZE]
        _verify(_tag(self.token, b"response", self.nonce, body), packet[-SIZE:])
        return decode(body[4:])

    def call(self, sock, request):
        deadline = monotonic() + sock.gettimeout()
        sock.sendall(self.hello)
        proof = _exact(sock, 2 * SIZE, deadline)
        sock.sendall(self.request(proof, encode(request)))
        header = _exact(sock, 4, deadline)
        return self.result(header + _exact(sock, _length(header) + SIZE, deadline))


def respond(sock, token, read):
    deadline = monotonic() + sock.gettimeout()
    nonce = _exact(sock, SIZE, deadline) + secrets.token_bytes(SIZE)
    sock.sendall(nonce[SIZE:] + _tag(token, b"server", nonce))
    header = _exact(sock, 4, deadline)
    body = _exact(sock, _length(header), deadline)
    _verify(_tag(token, b"request", nonce, header + body), _exact(sock, SIZE, deadline))
    sock.settimeout(.25)
    try:
        packet = encode({"result": read(decode(body))})
    except Error as exc:
        packet = encode({"error": str(exc)})
    sock.sendall(packet + _tag(token, b"response", nonce, packet))
