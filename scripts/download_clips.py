#!/usr/bin/env python3
"""Download compressed audio for multi-segment CLAP embedding."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.audio_segments import compute_download_window
from lib.clips import clip_extension, clip_path
from lib.download_pool import run_parallel_downloads
from lib.paths import get_paths, load_config


def main() -> int:
    cfg = load_config()
    pipe = cfg["pipeline"]
    max_d = int(pipe["max_duration_sec"])
    clip_dur = float(pipe["clip_duration_sec"])
    positions = [float(x) for x in pipe.get("segment_positions", [0.2, 0.5, 0.75])]
    download_mode = str(pipe.get("download_mode", "segment_span"))
    audio_format = str(pipe.get("audio_format", "mp3"))
    audio_quality = str(pipe.get("audio_quality", "5"))
    ext = clip_extension()

    default_workers = int(pipe.get("download_workers", 4))
    stagger_sec = float(pipe.get("download_stagger_sec", 0.75))
    pause_sec = float(pipe.get("download_rate_limit_pause_sec", 45))
    sleep_interval = float(pipe.get("download_sleep_interval", 1.0))
    max_sleep_interval = float(pipe.get("download_max_sleep_interval", 3.0))
    retries = int(pipe.get("download_retries", 3))

    ap = argparse.ArgumentParser(description="Download audio clips for catalog tracks.")
    ap.add_argument("--limit", type=int, default=0, help="Optional cap on downloads.")
    ap.add_argument(
        "--workers",
        type=int,
        default=default_workers,
        help=f"Parallel download workers (default: {default_workers}).",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Re-download even when a clip file already exists.",
    )
    args = ap.parse_args()

    paths = get_paths()
    if not paths.catalog_csv.exists():
        raise SystemExit(f"Missing catalog: {paths.catalog_csv}. Run scrape_catalog.py first.")

    df = pd.read_csv(paths.catalog_csv)
    if args.limit:
        df = df.head(args.limit)

    jobs: list[tuple[str, Path, int, int]] = []
    skipped_existing = 0
    for _, row in df.iterrows():
        vid = str(row["youtube_id"])
        if not args.force and clip_path(paths.clips_dir, vid) is not None:
            skipped_existing += 1
            continue
        out = paths.clips_dir / f"{vid}.{ext}"
        start, dur = compute_download_window(
            row.get("duration_sec"),
            positions,
            clip_dur,
            max_d,
            mode=download_mode,
        )
        jobs.append((vid, out, start, dur))

    print(
        f"Downloading {len(jobs)} clips with {args.workers} workers "
        f"(stagger={stagger_sec}s, already_on_disk={skipped_existing}, force={args.force})"
    )

    pbar = tqdm(total=len(jobs), desc="download", unit="clip")

    def _on_result(result, done, total):
        if not result.ok and not result.skipped and result.error:
            tag = "RATE-LIMIT" if result.rate_limited else "FAIL"
            tqdm.write(f"{tag} {result.youtube_id}: {result.error[:200]}")
        pbar.update(1)

    ok, fail, skipped, rate_limited = run_parallel_downloads(
        jobs,
        workers=args.workers,
        stagger_sec=stagger_sec,
        pause_sec=pause_sec,
        audio_format=audio_format,
        audio_quality=audio_quality,
        sleep_interval=sleep_interval,
        max_sleep_interval=max_sleep_interval,
        retries=retries,
        on_result=_on_result,
    )
    pbar.close()

    on_disk = sum(
        1
        for vid in df["youtube_id"].astype(str)
        if clip_path(paths.clips_dir, vid) is not None
    )
    print(
        f"Clips: {ok} new, {skipped_existing + skipped} skipped (on disk), {fail} failed "
        f"({rate_limited} rate-limited) · {on_disk}/{len(df)} catalog tracks have clips "
        f"in {paths.clips_dir}"
    )
    return 0 if ok or skipped_existing or skipped else 1


if __name__ == "__main__":
    raise SystemExit(main())
