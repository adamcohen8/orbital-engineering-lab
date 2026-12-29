"""Length-prefixed UTF-8 JSON. All operations require a connected private socket."""

from __future__ import annotations

import json
import math
import struct
from time import monotonic

from ..contracts import MAX_BYTES, Error


def _number(text):
    value = float(text)
    if not math.isfinite(value):
        raise Error("invalid_number")
    return value


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise Error("duplicate_key")
    return result


def encode(value):
    body = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
    if not 0 < len(body) <= MAX_BYTES:
        raise Error("invalid_length")
    return struct.pack("!I", len(body)) + body


def send(sock, value):
    sock.sendall(encode(value))


def _exact(sock, count, deadline):
    buf = bytearray()
    while len(buf) < count:
        if deadline is not None:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("frame_timeout")
            sock.settimeout(remaining)
        data = sock.recv(count - len(buf))
        if not data:
            raise EOFError("disconnected")
        buf.extend(data)
    return buf


def receive(sock):
    timeout = sock.gettimeout()
    deadline = None if timeout is None else monotonic() + timeout
    try:
        return _read_frame(sock, deadline)
    finally:
        sock.settimeout(timeout)


def _read_frame(sock, deadline):
    size, = struct.unpack("!I", _exact(sock, 4, deadline))
    if not 0 < size <= MAX_BYTES:
        raise Error("invalid_length")
    return decode(_exact(sock, size, deadline))


def decode(body):
    try:
        data = json.loads(body.decode("utf-8"), parse_float=_number,
                          parse_constant=_number, object_pairs_hook=_unique)
    except (ValueError, RecursionError) as exc:
        raise Error("invalid_json") from exc
    if not isinstance(data, dict):
        raise Error("invalid_record")
    return data
