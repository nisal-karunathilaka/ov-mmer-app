from __future__ import annotations

import os
import sys
from pathlib import Path


def app_root() -> Path:
    return Path(__file__).resolve().parents[1]


def venv_python() -> Path:
    """Prefer OV-MMER-APP/.venv/bin/python when present."""
    candidate = app_root() / ".venv" / "bin" / "python"
    return candidate if candidate.exists() else Path(sys.executable)


def venv_bin(name: str) -> Path:
    candidate = app_root() / ".venv" / "bin" / name
    return candidate if candidate.exists() else Path(name)


def ytdlp_base_args() -> list[str]:
    """Common yt-dlp flags; enable Node JS runtime when available (YouTube EJS)."""
    args = ["--no-update"]
    node = venv_bin("node")
    if not node.exists():
        import shutil

        node_path = shutil.which("node")
        if node_path:
            node = Path(node_path)
    if node.exists():
        args.extend(["--js-runtimes", f"node:{node}"])
    args.extend(["--remote-components", "ejs:github"])
    return args


def ensure_venv() -> Path:
    py = venv_python()
    if not (app_root() / ".venv").exists():
        raise RuntimeError(
            "OV-MMER-APP virtual environment not found.\n"
            "Create it from the app root:  ./run setup"
        )
    return py
