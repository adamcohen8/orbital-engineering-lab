"""Managed installation, update, and user-workspace support for OEL."""

_CONTRACT_EXPORTS = frozenset(
    {
        "CHANNEL_CONFIG_SCHEMA",
        "INSTALLATION_RECORD_SCHEMA",
        "RELEASE_MANIFEST_SCHEMA",
        "WORKSPACE_SCHEMA",
    }
)


def __getattr__(name: str):
    """Load installation contracts and paths only when callers use them."""

    if name in _CONTRACT_EXPORTS:
        from . import contracts

        return getattr(contracts, name)
    if name == "InstallationPaths":
        from .paths import InstallationPaths

        return InstallationPaths
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "CHANNEL_CONFIG_SCHEMA",
    "INSTALLATION_RECORD_SCHEMA",
    "RELEASE_MANIFEST_SCHEMA",
    "WORKSPACE_SCHEMA",
    "InstallationPaths",
]
