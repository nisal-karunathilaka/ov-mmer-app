#!/usr/bin/env python3
"""Resolve and cache original release years for catalog tracks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.paths import get_paths, load_config
from lib.release_year import (
    load_year_cache,
    release_year_ok,
    resolve_release_year,
    save_year_cache,
)


from lib.release_year import load_year_cache


def apply_cached_years(df: pd.DataFrame, cache_path: Path) -> pd.DataFrame:
    """Attach release years from cache only (no network)."""
    cache = load_year_cache(cache_path)
    out = df.copy()
    years = []
    sources = []
    for vid in out["youtube_id"].astype(str):
        entry = cache.get(vid, {})
        years.append(entry.get("release_year"))
        sources.append(str(entry.get("source", "unknown")) if vid in cache else "unknown")
    out["release_year"] = years
    out["release_year_source"] = sources
    return out


def enrich_dataframe(
    df: pd.DataFrame,
    cache_path: Path,
    *,
    use_musicbrainz: bool,
    refresh: bool,
) -> pd.DataFrame:
    cache = {} if refresh else load_year_cache(cache_path)
    out = df.copy()
    years: list[int | None] = []
    sources: list[str] = []

    for _, row in tqdm(out.iterrows(), total=len(out), desc="release_year"):
        vid = str(row["youtube_id"])
        if not refresh and vid in cache:
            entry = cache[vid]
            years.append(entry.get("release_year"))
            sources.append(str(entry.get("source", "cache")))
            continue

        year, source = resolve_release_year(
            youtube_id=vid,
            title=str(row.get("title", "")),
            channel=str(row.get("channel", "")),
            artist=str(row.get("artist", "")) if pd.notna(row.get("artist")) else None,
            use_musicbrainz=use_musicbrainz,
        )
        cache[vid] = {
            "release_year": year,
            "source": source,
            "title": str(row.get("title", "")),
        }
        years.append(year)
        sources.append(source)
        if len(cache) % 25 == 0:
            save_year_cache(cache_path, cache)

    save_year_cache(cache_path, cache)
    out["release_year"] = years
    out["release_year_source"] = sources
    return out


def main() -> int:
    cfg = load_config()
    pipe = cfg["pipeline"]
    paths = get_paths()
    cache_path = paths.catalog_csv.parent / "release_year_cache.json"

    ap = argparse.ArgumentParser(description="Enrich catalog with original release years.")
    ap.add_argument("--refresh", action="store_true", help="Ignore cache and re-fetch all.")
    ap.add_argument("--no-musicbrainz", action="store_true", help="Skip MusicBrainz lookups.")
    ap.add_argument(
        "--apply-cutoff",
        action="store_true",
        help="Drop rows below min_release_year (and unknown if required).",
    )
    args = ap.parse_args()

    if not paths.catalog_csv.exists():
        raise SystemExit(f"Missing catalog: {paths.catalog_csv}")

    df = pd.read_csv(paths.catalog_csv)
    df = enrich_dataframe(
        df,
        cache_path,
        use_musicbrainz=not args.no_musicbrainz,
        refresh=args.refresh,
    )

    if args.apply_cutoff:
        min_year = int(pipe.get("min_release_year", 1980))
        require_known = bool(pipe.get("require_release_year", True))
        before = len(df)
        df = df[
            df["release_year"].apply(
                lambda y: release_year_ok(
                    int(y) if pd.notna(y) else None,
                    min_year=min_year,
                    require_known=require_known,
                )
            )
        ].copy()
        print(f"Year gate (>={min_year}): kept {len(df)}/{before}")

    paths.catalog_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(paths.catalog_csv, index=False)
    print(f"Wrote enriched catalog: {paths.catalog_csv} ({len(df)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
