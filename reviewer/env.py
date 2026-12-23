"""Lightweight .env loader with zero external dependencies."""

from __future__ import annotations

import os
from pathlib import Path


def load_dotenv_if_present(
    search_start: str | Path | None = None,
    *,
    override: bool = False,
) -> Path | None:
    """Load key=value pairs from the nearest .env file into os.environ.

    Searches from ``search_start`` (default: repository root / CWD) up through
    parent directories. Existing environment variables are preserved unless
    ``override=True``.
    """
    candidates: list[Path] = []
    if search_start is not None:
        base = Path(search_start).resolve()
        candidates.extend([base, *base.parents])
    else:
        cwd = Path.cwd().resolve()
        pkg_root = Path(__file__).resolve().parents[1]
        for root in (cwd, pkg_root):
            for p in (root, *root.parents):
                if p not in candidates:
                    candidates.append(p)

    env_file: Path | None = None
    for directory in candidates:
        candidate = directory / ".env"
        if candidate.is_file():
            env_file = candidate
            break

    if env_file is None:
        return None

    try:
        raw_lines = env_file.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None

    for raw in raw_lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        else:
            # Strip inline comments for unquoted values (e.g. `auto # comment`)
            if " #" in val:
                val = val.split(" #", 1)[0].strip()
        if override or key not in os.environ or not os.environ.get(key):
            os.environ[key] = val

    return env_file
