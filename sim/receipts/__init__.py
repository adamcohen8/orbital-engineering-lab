"""Executable YAML studies. Importing the package does not load a solver."""

from __future__ import annotations

__all__ = ["create", "export", "load", "prepare", "run", "save", "validate", "evidence"]


def __getattr__(name):
    if name == "evidence":
        import importlib

        return importlib.import_module(".evidence", __name__)
    if name == "write_review":
        from .od_review import write_review

        return write_review
    if name in __all__:
        from . import api

        return getattr(api, name)
    raise AttributeError(name)
