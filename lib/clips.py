from __future__ import annotations

from pathlib import Path

from .paths import get_paths, load_config


def clip_extension() -> str:
    fmt = str(load_config()["pipeline"].get("audio_format", "mp3")).lower().lstrip(".")
    return fmt


def clip_path(clips_dir: Path, youtube_id: str) -> Path | None:
    """Return existing clip file (.mp3 or legacy .wav)."""
    ext = clip_extension()
    for suffix in (ext, "mp3", "wav", "m4a", "opus"):
        p = clips_dir / f"{youtube_id}.{suffix}"
        if p.exists() and p.stat().st_size > 1000:
            return p
    return None
