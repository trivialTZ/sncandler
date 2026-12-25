"""sncandler: Type Ia supernova and host-galaxy analysis, held up to the light."""
from __future__ import annotations

import os
from pathlib import Path

__version__ = "0.11.1"


def _env(suffix: str, default: str = "") -> str:
    """Read $SNCANDLER_<suffix>, falling back to legacy $SNIAKIT_<suffix> when unset."""
    val = os.environ.get(f"SNCANDLER_{suffix}")
    if val is not None:
        return val
    val = os.environ.get(f"SNIAKIT_{suffix}")
    return default if val is None else val


def _user_dir(suffix: str, base: str) -> Path:
    """Resolve a user data directory ($SNCANDLER_<suffix>, legacy $SNIAKIT_<suffix>,
    ~/<base>/sncandler, or existing legacy ~/<base>/sniakit)."""
    env = _env(suffix)
    if env:
        return Path(env).expanduser()
    primary = Path.home() / base / "sncandler"
    legacy = Path.home() / base / "sniakit"
    if not primary.exists() and legacy.exists():
        return legacy
    return primary
