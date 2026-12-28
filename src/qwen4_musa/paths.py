"""Path resolution helpers for compiled MUSA libraries and repo root."""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent.parent


def get_build_dir() -> Path:
    override = os.environ.get("QWEN4_MUSA_BUILD_DIR", "").strip()
    if override:
        return Path(override)
    # Editable install: <repo>/build; wheel install: fall back to sibling build/
    for cand in (REPO_ROOT / "build", PACKAGE_DIR / "build"):
        if cand.is_dir():
            return cand
    return REPO_ROOT / "build"


def lib_path(filename: str) -> str:
    return str(get_build_dir() / filename)
