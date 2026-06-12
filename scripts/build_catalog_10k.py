#!/usr/bin/env python3
"""Build exactly 10k unique Sinhala tracks: distributors first, then artist channels."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
for p in (str(ROOT), str(SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from lib.catalog_export import prepare_export
from lib.index_store import indexed_youtube_ids
from lib.paths import get_paths, load_config
from enrich_release_years import apply_cached_years, enrich_dataframe
from scrape_catalog import cap_catalog_exact, scrape_catalog_pool


def main() -> int:
    cfg = load_config()
    pipe = cfg["pipeline"]
    paths = get_paths()
    target = int(pipe.get("song_list_target") or 10000)

    ap = argparse.ArgumentParser(description="Scrape distributors + artists and cap catalog at 10k.")
    ap.add_argument("--target", type=int, default=target)
    ap.add_argument("--sync-catalog", action="store_true", help="Write catalog.csv and song_list_10k.csv")
    ap.add_argument("--skip-scrape", action="store_true", help="Reuse catalog_staging.csv")
    ap.add_argument("--skip-enrich", action="store_true", help="Use cached years only (no API calls)")
    args = ap.parse_args()

    staging = paths.catalog_csv.parent / "catalog_staging.csv"
    out_csv = Path(pipe.get("song_list_csv") or "demo/data/song_list_10k.csv")
    if not out_csv.is_absolute():
        out_csv = ROOT / out_csv
    cache_path = paths.catalog_csv.parent / "release_year_cache.json"
    indexed = indexed_youtube_ids(paths.index_npz)

    print(f"10k catalog build — target {args.target} ({len(indexed)} already indexed)")
    print("Year filter: OFF (min_release_year=0)")

    if not args.skip_scrape:
        channel_files = []
        if paths.distributor_channels_file.exists():
            channel_files.append(paths.distributor_channels_file)
            print(f"Distributors: {paths.distributor_channels_file}")
        if paths.channels_file.exists():
            channel_files.append(paths.channels_file)
            print(f"Artist channels: {paths.channels_file}")
        print("\n>>> Deep scrape (popular sort, quality filters only)...")
        df = scrape_catalog_pool(channel_files, use_bootstrap=False)
        staging.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(staging, index=False)
        print(f"Staging pool: {len(df)} unique tracks after filters")
    elif not staging.exists():
        raise SystemExit(f"Missing {staging}. Run without --skip-scrape.")

    df = pd.read_csv(staging)
    print(f"Loaded staging: {len(df)} rows")

    min_year = int(pipe.get("min_release_year", 0) or 0)
    skip_enrich = args.skip_enrich or min_year <= 0
    if skip_enrich:
        print("\n>>> Release years: cache-only (year filter disabled)...")
        df = apply_cached_years(df, cache_path)
    else:
        print("\n>>> Enrich release years...")
        df = enrich_dataframe(df, cache_path, use_musicbrainz=False, refresh=False)

    before_cap = len(df)
    df = cap_catalog_exact(df, args.target, paths)
    print(f"Capped to {len(df)}/{before_cap} (target {args.target})")

    export = prepare_export(df, indexed, pipe)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    export.to_csv(out_csv, index=False)

    meta = {
        "timestamp": datetime.now().isoformat(),
        "target": args.target,
        "n_exported": int(len(export)),
        "n_indexed_in_list": int(export["already_indexed"].sum()),
        "n_pending_download": int((export["download_status"] == "pending_download").sum()),
        "min_release_year": int(pipe.get("min_release_year", 0)),
        "n_staging_before_cap": before_cap,
        "output_csv": str(out_csv),
        "staging_csv": str(staging),
    }
    meta_path = out_csv.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    if args.sync_catalog:
        export.drop(columns=["youtube_url", "duration_min", "already_indexed", "download_status"]).to_csv(
            paths.catalog_csv,
            index=False,
        )
        print(f"Synced catalog.csv ({len(export)} rows)")

    print(f"\nWrote {out_csv} ({len(export)} tracks)")
    if len(export) < args.target:
        print(
            f"SHORTFALL: {args.target - len(export)} tracks missing — "
            "add distributor/artist channels or relax quality filters.",
            file=sys.stderr,
        )
        return 1
    if len(export) > args.target:
        print(f"WARN: exported {len(export)} > {args.target}", file=sys.stderr)
    print("\nNext:\n  ./run download --workers 4\n  ./run index --skip-indexed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
