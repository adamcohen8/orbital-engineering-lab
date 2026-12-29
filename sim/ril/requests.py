"""Shared wire requests for synchronous and interactive observers."""

from .contracts import VERSION, Error, names


def subscription(caps, objects, channels, cursor=None):
    if caps.get("version") != VERSION:
        raise Error("incompatible_version")
    return dict(op="read", version=VERSION, session=caps["session"],
                generation=caps["generation"], objects=names(objects),
                channels=names(channels), tick=None, status=None, cursor=cursor)


def advanced(request, data):
    if any(data[k] != request[k] for k in ("session", "generation")):
        raise Error("stale_generation")
    return dict(request, **{k: data[k] for k in ("tick", "cursor", "status")})
