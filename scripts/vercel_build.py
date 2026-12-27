"""Vercel build step: publish the static client in ``web/`` from ``public/``.

Vercel serves ``public/`` from its CDN at the matching root paths, and routes
anything that is not a static file to the FastAPI function in ``app/main.py``.
Keeping ``web/`` as the single source of truth means Vercel and the GitHub Pages
workflow deploy the exact same client without duplicating files.
"""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build_static_dir(source: Path | None = None, target: Path | None = None) -> Path:
    """Copy ``web/`` into the build output directory used by Vercel."""
    src = source or ROOT / "web"
    dst = target or ROOT / "public"
    if not src.is_dir():
        raise FileNotFoundError(f"static client directory not found: {src}")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    return dst


if __name__ == "__main__":
    out = build_static_dir()
    print(f"Built static client in {out}")
