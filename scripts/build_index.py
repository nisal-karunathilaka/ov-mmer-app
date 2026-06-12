#!/usr/bin/env python3
"""Build audio-only student embedding index for the demo catalog."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.audio_segments import compute_download_window
from lib.clips import clip_path
from lib.inference import (
    clap_embed_multi_segment,
    load_clap_model,
    load_student_model,
    student_audio_only,
)
from lib.index_store import indexed_youtube_ids, load_index_arrays, merge_index_arrays
from lib.paths import get_paths, load_config


def main() -> int:
    ap = argparse.ArgumentParser(description="Build demo embedding index (CLAP + audio-only student).")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on tracks.")
    ap.add_argument(
        "--skip-indexed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep existing index.npz entries and only embed new tracks (default: true).",
    )
    args = ap.parse_args()

    paths = get_paths()
    cfg = load_config()
    sample_rate = int(cfg["pipeline"]["sample_rate"])
    clip_dur = float(cfg["pipeline"]["clip_duration_sec"])
    positions = [float(x) for x in cfg["pipeline"].get("segment_positions", [0.2, 0.5, 0.75])]
    segment_strategy = str(cfg["pipeline"].get("segment_strategy", "tri_mean"))

    download_mode = str(cfg["pipeline"].get("download_mode", "segment_span"))
    max_d = int(cfg["pipeline"]["max_duration_sec"])

    if not paths.catalog_csv.exists():
        raise SystemExit(f"Missing catalog: {paths.catalog_csv}")

    df = pd.read_csv(paths.catalog_csv)
    if args.limit:
        df = df.head(args.limit)

    existing = load_index_arrays(paths.index_npz) if args.skip_indexed else None
    existing_ids = indexed_youtube_ids(paths.index_npz) if args.skip_indexed else set()
    if existing is not None:
        print(f"Loaded existing index: {len(existing['youtube_ids'])} tracks")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading models on {device}...")
    clap_model, _ = load_clap_model(str(device))
    student = load_student_model(device)

    new_ids: list[str] = []
    new_titles: list[str] = []
    new_artists: list[str] = []
    new_embeddings: list[np.ndarray] = []
    failed: list[str] = []
    skipped = 0

    pending = df[~df["youtube_id"].astype(str).isin(existing_ids)] if existing_ids else df
    for _, row in tqdm(pending.iterrows(), total=len(pending), desc="embed"):
        vid = str(row["youtube_id"])
        if vid in existing_ids:
            skipped += 1
            continue
        clip = clip_path(paths.clips_dir, vid)
        if clip is None:
            failed.append(vid)
            continue
        offset_sec = 0.0
        if segment_strategy == "tri_mean":
            offset_sec, _ = compute_download_window(
                row.get("duration_sec"),
                positions,
                clip_dur,
                max_d,
                mode=download_mode,
            )
        try:
            if segment_strategy == "tri_mean":
                clap_vec = clap_embed_multi_segment(
                    clap_model,
                    clip,
                    duration_sec=row.get("duration_sec"),
                    sample_rate=sample_rate,
                    clip_dur=clip_dur,
                    positions=positions,
                    audio_offset_sec=float(offset_sec),
                )
            else:
                from lib.inference import clap_embed_file

                clap_vec = clap_embed_file(clap_model, clip, sample_rate=sample_rate)
            emb = student_audio_only(student, clap_vec, device)
            new_ids.append(vid)
            new_titles.append(str(row.get("title", "")))
            new_artists.append(str(row.get("artist", "")))
            new_embeddings.append(emb)
        except Exception as exc:
            print(f"FAIL {vid}: {exc}", file=sys.stderr)
            failed.append(vid)

    try:
        merged = merge_index_arrays(existing, new_ids, new_titles, new_artists, new_embeddings)
    except ValueError:
        raise SystemExit(
            "No embeddings produced. Ensure clips exist and checkpoints are under models/ (see config.yaml)."
        ) from None

    mat = merged["embeddings"]
    paths.index_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        paths.index_npz,
        youtube_ids=merged["youtube_ids"],
        titles=merged["titles"],
        artists=merged["artists"],
        embeddings=mat,
    )

    meta = {
        "timestamp": datetime.now().isoformat(),
        "n": int(len(merged["youtube_ids"])),
        "n_new": len(new_ids),
        "n_skipped_existing": skipped,
        "dim": int(mat.shape[1]),
        "failed": failed,
        "index_npz": str(paths.index_npz),
        "mode": "audio_only",
        "variant": cfg["models"]["variant"],
        "segment_strategy": segment_strategy,
        "segment_positions": positions,
    }
    meta_path = paths.index_npz.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"Wrote index: {paths.index_npz} "
        f"({meta['n']} total, +{len(new_ids)} new, skipped_existing={skipped}, failed={len(failed)})"
    )

    if cfg["pipeline"].get("delete_clips_after_index", False):
        deleted = 0
        for clip_file in paths.clips_dir.iterdir():
            if clip_file.is_file() and clip_file.name not in {".gitkeep", ".DS_Store"}:
                clip_file.unlink()
                deleted += 1
        print(f"Deleted {deleted} clip file(s) (delete_clips_after_index=true)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
