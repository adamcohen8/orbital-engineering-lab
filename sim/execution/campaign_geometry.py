"""Pool-scoped, one-writer transport for one immutable ONP epoch schedule."""

from __future__ import annotations

import hashlib
import struct

_HEADER = struct.Struct("=32s32sI")
_CAPACITY = 12 * 1024 * 1024


def create_geometry_slot(context):
    """Allocate once at process launch. Resource pressure leaves live stages."""
    try:
        return context.RawArray("B", _CAPACITY), context.Lock()
    except (MemoryError, OSError, RuntimeError):
        return None


class CampaignGeometry:
    """Copy once per worker. A different history never evicts the first one."""

    def __init__(self, slot):
        self.buffer, self.lock = slot
        self.local = None

    def __call__(self, signature, build):
        key = hashlib.sha256(repr(signature).encode("utf-8")).digest()
        if self.local is not None:
            return self.local[1] if self.local[0] == key else None
        if not self.lock.acquire(timeout=1.0):
            return None
        try:
            data = memoryview(self.buffer).cast("B")
            stored, digest, size = _HEADER.unpack_from(data)
            body = data[_HEADER.size :]
            if size:
                if stored != key or size > len(body):
                    return None
                payload = bytes(body[:size])
                if hashlib.sha256(payload).digest() != digest:
                    return None
            else:
                payload = build()
                if not payload or len(payload) > len(body):
                    return None
                body[: len(payload)] = payload
                _HEADER.pack_into(data, 0, key, hashlib.sha256(payload).digest(), len(payload))
            self.local = key, payload
            return payload
        finally:
            self.lock.release()


def install_geometry_slot(slot):
    from sim.dynamics.orbit.rust_stage_context import _geometry_provider

    _geometry_provider.set(CampaignGeometry(slot) if slot is not None else None)
