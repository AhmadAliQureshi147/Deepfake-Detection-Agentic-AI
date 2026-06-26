"""Deprecated shim. The fusion logic moved to `tools/fusion.py` per the
plan layout. Existing imports continue to work."""

from .tools.fusion import fuse_evidence  # noqa: F401

__all__ = ["fuse_evidence"]
