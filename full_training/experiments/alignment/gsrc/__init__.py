"""GSRC: geometry-supported regional correspondence for F05a-style visual correction.

This package is an independent research series.  It reuses the V3 checkpoint,
telemetry, pairing and reporting primitives but never registers itself into the V3
slot registry, never reads/writes V3 ``runs/v3`` state implicitly, and leaves the
F05a/D0 model and evaluator code paths byte-for-byte unchanged when GSRC is off.
"""

__all__ = ["protocol"]
