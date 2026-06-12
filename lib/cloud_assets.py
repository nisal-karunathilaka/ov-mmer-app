"""Fetch demo assets for Streamlit Community Cloud (index too large for git)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from urllib.parse import urlparse

import requests

from .paths import get_paths


def _download(url: str, dest: Path, *, chunk_mb: int = 8) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url} -> {dest}", file=sys.stderr)
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        done = 0
        with tmp.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=chunk_mb * 1024 * 1024):
                if chunk:
                    f.write(chunk)
                    done += len(chunk)
                    if total:
                        pct = 100 * done / total
                        print(f"  {pct:.1f}%", end="\r", file=sys.stderr)
    tmp.replace(dest)
    print(f"\nSaved {dest} ({dest.stat().st_size / 1e6:.1f} MB)", file=sys.stderr)


def ensure_index() -> Path:
    """Return path to index.npz; download from URL if missing."""
    paths = get_paths()
    index_path = paths.index_npz
    if index_path.is_file() and index_path.stat().st_size > 1000:
        return index_path

    url = (
        os.environ.get("OVMMER_INDEX_URL")
        or _secret("ovmmer_index_url")
        or _secret("OVMMER_INDEX_URL")
    )
    if not url:
        raise FileNotFoundError(
            f"Missing search index: {index_path}\n\n"
            "For Streamlit Cloud, set a direct download URL in Secrets:\n"
            '  ovmmer_index_url = "https://…/index.npz"\n\n'
            "Upload demo/data/index.npz to GitHub Releases, Hugging Face, or cloud storage.\n"
            "Local build: pip install -r requirements-build.txt && ./run index"
        )

    parsed = urlparse(url)
    if not parsed.scheme.startswith("http"):
        raise ValueError(f"Invalid OVMMER_INDEX_URL: {url}")

    _download(url, index_path)
    return index_path


def _secret(key: str) -> str | None:
    try:
        import streamlit as st

        if key in st.secrets:
            return str(st.secrets[key])
    except Exception:
        pass
    return None
