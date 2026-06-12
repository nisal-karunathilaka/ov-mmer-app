#!/usr/bin/env python3
"""Scrape Sinhala catalog metadata from official YouTube channels."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlencode, urlparse

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.catalog_filters import (
    duration_ok,
    normalize_title,
    should_drop,
)
from lib.catalog_tiers import apply_tier_passes
from lib.index_store import catalog_rows_for_ids, indexed_youtube_ids
from lib.paths import get_paths, load_config
from lib.release_year import load_year_cache, release_year_ok
from lib.runtime import venv_python, ytdlp_base_args


def _quality_score(title: str) -> int:
    t = (title or "").lower()
    score = 0
    if "official music video" in t:
        score += 14
    elif "official video" in t:
        score += 12
    elif "official audio" in t:
        score += 10
    elif "official visualizer" in t:
        score += 9
    elif "official lyric video" in t or "official lyrical video" in t:
        score += 7
    if "music video" in t:
        score += 4
    if "feat" in t or "ft." in t:
        score += 1
    if "mash" in t:
        score -= 8
    if "live" in t:
        score -= 6
    if "episode" in t:
        score -= 10
    return score


def _yt_dlp_cmd() -> list[str]:
    return [str(venv_python()), "-m", "yt_dlp"]


def _read_channels(path: Path) -> list[str]:
    urls = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            urls.append(line.split("#", 1)[0].strip())
    return urls


def _normalize_scrape_urls(url: str, sort_popular: bool) -> list[str]:
    url = url.replace("music.youtube.com", "www.youtube.com").strip()
    if not url.startswith("http"):
        url = "https://www.youtube.com/" + url.lstrip("/")

    parsed = urlparse(url)
    path = parsed.path.rstrip("/")
    base = f"{parsed.scheme}://{parsed.netloc}"

    candidates: list[str] = []
    if "/channel/" in path or path.startswith("/@"):
        channel_root = f"{base}{path.rstrip('/')}"
        videos_path = f"{path.rstrip('/')}/videos" if not path.endswith("/videos") else path
        is_legacy_channel_id = "/channel/UC" in path and not path.startswith("/@")
        if is_legacy_channel_id:
            # YouTube Topic / auto-generated channels expose uploads on the channel tab.
            candidates.append(channel_root)
            if not path.endswith("/videos"):
                if sort_popular:
                    candidates.append(f"{base}{videos_path}?{urlencode({'view': '0', 'sort': 'p'})}")
                candidates.append(f"{base}{videos_path}")
        else:
            if not path.endswith("/videos"):
                if sort_popular:
                    candidates.append(f"{base}{videos_path}?{urlencode({'view': '0', 'sort': 'p'})}")
                candidates.append(f"{base}{videos_path}")
            candidates.append(channel_root)
    else:
        candidates.append(url)

    seen: set[str] = set()
    out: list[str] = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def _scrape_channel(url: str, per_channel_limit: int = 0) -> list[dict]:
    cmd = _yt_dlp_cmd() + [
        "--flat-playlist",
        "--print",
        "%(id)s\t%(title)s\t%(channel)s\t%(duration)s\t%(view_count)s",
    ]
    if per_channel_limit:
        cmd += ["--playlist-end", str(per_channel_limit)]
    cmd.append(url)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        print(f"WARN: scrape failed for {url}: {proc.stderr.strip()}", file=sys.stderr)
        return []

    rows = []
    for line in proc.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        vid, title, channel, duration = parts[0], parts[1], parts[2], parts[3]
        view_count = parts[4] if len(parts) > 4 else None
        if not vid or vid.startswith("http"):
            continue
        rows.append(
            {
                "youtube_id": vid,
                "title": title,
                "artist": channel,
                "channel": channel,
                "duration_sec": float(duration) if duration not in ("NA", "None", "") else None,
                "view_count": int(view_count) if view_count and str(view_count).isdigit() else 0,
                "source_channel": url,
            }
        )
    return rows


def _scrape_source(url: str, per_channel_limit: int, sort_popular: bool) -> list[dict]:
    for candidate in _normalize_scrape_urls(url, sort_popular=sort_popular):
        rows = _scrape_channel(candidate, per_channel_limit=per_channel_limit)
        if rows:
            for row in rows:
                row["source_channel"] = url
            return rows
    return []


def _sample_diverse_catalog(df: pd.DataFrame, limit: int) -> pd.DataFrame:
    """Round-robin across channels so all artists contribute to the demo catalog."""
    if limit <= 0 or len(df) <= limit:
        return df.reset_index(drop=True)

    ranked = df.sort_values(
        ["source_channel", "quality_score", "view_count", "duration_sec"],
        ascending=[True, False, False, False],
    )
    groups = {
        src: grp.reset_index(drop=True)
        for src, grp in ranked.groupby("source_channel", sort=False)
    }
    keys = list(groups.keys())
    picked: list[pd.Series] = []
    round_idx = 0
    while len(picked) < limit:
        added = False
        for key in keys:
            grp = groups[key]
            if round_idx < len(grp):
                picked.append(grp.iloc[round_idx])
                added = True
                if len(picked) >= limit:
                    break
        if not added:
            break
        round_idx += 1

    out = pd.DataFrame(picked)
    if len(out) < limit:
        remaining = ranked[~ranked["youtube_id"].isin(out["youtube_id"])]
        need = limit - len(out)
        out = pd.concat([out, remaining.head(need)], ignore_index=True)
    return out.head(limit).reset_index(drop=True)


def _channel_scrape_limit(url: str, pipe: dict, *, source_label: str = "") -> int:
    if source_label == "distributor_channels":
        return int(pipe.get("per_channel_scrape_limit_distributors", 0) or 0)
    is_topic = "/channel/UC" in url and "/@" not in url
    if is_topic:
        return int(pipe.get("per_channel_scrape_limit_topic") or pipe.get("per_channel_scrape_limit", 50))
    return int(pipe.get("per_channel_scrape_limit_handles") or pipe.get("per_channel_scrape_limit", 50))


def _apply_year_gate(df: pd.DataFrame, pipe: dict, cache_path: Path) -> pd.DataFrame:
    min_year = int(pipe.get("min_release_year", 0) or 0)
    if min_year <= 0:
        return df

    # During scrape, drop only known pre-cutoff years; defer unknown to enrich+prune.
    if "release_year" in df.columns:
        gated = df[
            df["release_year"].apply(
                lambda y: release_year_ok(
                    int(y) if pd.notna(y) else None,
                    min_year=min_year,
                    require_known=False,
                )
            )
        ].copy()
        print(f"Year gate (>={min_year}, known only): {len(gated)}/{len(df)} rows")
        return gated

    cache = load_year_cache(cache_path)
    if not cache:
        print(
            f"WARN: min_release_year={min_year} but no release years yet. "
            "Run: ./run enrich-years --apply-cutoff",
            file=sys.stderr,
        )
        return df

    years = []
    for vid in df["youtube_id"].astype(str):
        entry = cache.get(vid, {})
        years.append(entry.get("release_year"))
    df = df.copy()
    df["release_year"] = years
    df["release_year_source"] = [
        cache.get(str(vid), {}).get("source", "cache") for vid in df["youtube_id"].astype(str)
    ]
    gated = df[
        df["release_year"].apply(
            lambda y: release_year_ok(
                int(y) if pd.notna(y) else None,
                min_year=min_year,
                require_known=False,
            )
        )
    ].copy()
    print(f"Year gate (>={min_year}, known only) from cache: {len(gated)}/{len(df)} rows")
    return gated


def _merge_pinned_indexed_tracks(
    df: pd.DataFrame,
    paths,
    limit: int,
) -> pd.DataFrame:
    """Keep already-indexed tracks in the catalog when expanding to a larger limit."""
    pinned_ids = indexed_youtube_ids(paths.index_npz)
    if not pinned_ids:
        if limit <= 0 or len(df) <= limit:
            return df.reset_index(drop=True)
        return _sample_diverse_catalog(df, limit)

    pinned_df = catalog_rows_for_ids(pinned_ids, paths.catalog_csv, paths.index_npz)
    if pinned_df.empty:
        if limit <= 0 or len(df) <= limit:
            return df.reset_index(drop=True)
        return _sample_diverse_catalog(df, limit)

    pinned_df = pinned_df.drop_duplicates(subset=["youtube_id"], keep="first")
    fresh = df[~df["youtube_id"].astype(str).isin(pinned_ids)].copy()
    if limit <= 0:
        out = pd.concat([pinned_df, fresh], ignore_index=True)
        return out.drop_duplicates(subset=["youtube_id"], keep="first").reset_index(drop=True)

    need = max(0, limit - len(pinned_df))
    if need:
        fresh = _sample_diverse_catalog(fresh, need)
    else:
        fresh = fresh.iloc[0:0]

    out = pd.concat([pinned_df, fresh], ignore_index=True)
    out = out.drop_duplicates(subset=["youtube_id"], keep="first")
    return out.head(limit).reset_index(drop=True)


def _read_channel_files(paths: list[Path]) -> list[tuple[str, str]]:
    """Return (url, source_label) preserving file order and de-duplicating URLs."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for path in paths:
        if not path.exists():
            continue
        label = path.stem
        for url in _read_channels(path):
            if url not in seen:
                seen.add(url)
                out.append((url, label))
    return out


def scrape_catalog_pool(
    channel_paths: list[Path],
    *,
    use_bootstrap: bool = False,
) -> pd.DataFrame:
    """Scrape channels and apply quality filters (no year gate, no row cap)."""
    paths = get_paths()
    cfg = load_config()
    pipe = cfg["pipeline"]

    rows: list[dict] = []
    if use_bootstrap and paths.bootstrap_catalog.exists():
        boot = pd.read_csv(paths.bootstrap_catalog)
        boot = boot[~boot["title"].str.contains("skip", case=False, na=False)]
        rows.extend(boot.to_dict(orient="records"))

    sort_popular = str(pipe.get("channel_sort", "popular")).lower() == "popular"
    for url, label in _read_channel_files(channel_paths):
        lim = _channel_scrape_limit(url, pipe, source_label=label)
        scraped = _scrape_source(url, per_channel_limit=lim, sort_popular=sort_popular)
        for row in scraped:
            row["source_label"] = label
        rows.extend(scraped)

    if not rows:
        raise RuntimeError("No catalog rows collected. Check channel lists and yt-dlp.")

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["youtube_id"], keep="first")

    min_d = int(pipe["min_duration_sec"])
    max_d = int(pipe["max_duration_sec"])
    mask = []
    for _, r in df.iterrows():
        title = str(r.get("title", ""))
        channel = str(r.get("channel", ""))
        if should_drop(title, channel):
            mask.append(False)
            continue
        if not duration_ok(r.get("duration_sec"), min_d, max_d):
            mask.append(False)
            continue
        mask.append(True)
    df = df[mask].copy()

    tier_cfg = pipe.get("catalog_tiers") or {}
    if tier_cfg:
        df = apply_tier_passes(df, tier_cfg, strict_default=bool(pipe.get("strict_studio_original", True)))
    else:
        from lib.catalog_filters import is_studio_original

        strict = bool(pipe.get("strict_studio_original", True))
        df = df[
            df.apply(
                lambda r: is_studio_original(str(r["title"]), str(r["channel"]), strict=strict),
                axis=1,
            )
        ].copy()
        df["quality_tier"] = "core"

    df["normalized_title"] = df["title"].map(normalize_title)
    df["quality_score"] = df["title"].map(_quality_score)
    missing_artist = df["artist"].isna() | df["artist"].astype(str).isin(["NA", "nan", ""])
    df.loc[missing_artist, "artist"] = df.loc[missing_artist, "title"].astype(str).str.split(" - ").str[0]
    df.loc[missing_artist, "channel"] = df.loc[missing_artist, "artist"]
    # Same song re-uploaded on different channels — keep highest quality/views.
    df = df.sort_values(["quality_score", "view_count", "duration_sec"], ascending=False)
    df = df.drop_duplicates(subset=["artist", "normalized_title"], keep="first")
    return df.reset_index(drop=True)


def cap_catalog_exact(df: pd.DataFrame, target: int, paths) -> pd.DataFrame:
    """Pin indexed tracks, then fill to exactly `target` by popularity/quality."""
    if target <= 0:
        return df.reset_index(drop=True)

    pinned_ids = indexed_youtube_ids(paths.index_npz)
    pinned_df = catalog_rows_for_ids(pinned_ids, paths.catalog_csv, paths.index_npz)
    if not pinned_df.empty:
        pinned_df = pinned_df.drop_duplicates(subset=["youtube_id"], keep="first")
        if "normalized_title" not in pinned_df.columns:
            pinned_df["normalized_title"] = pinned_df["title"].map(normalize_title)
        pinned_df = pinned_df.drop_duplicates(subset=["artist", "normalized_title"], keep="first")

    pool = df[~df["youtube_id"].astype(str).isin(pinned_ids)].copy()
    if not pinned_df.empty:
        pinned_keys = set(
            zip(pinned_df["artist"].astype(str), pinned_df["normalized_title"].astype(str))
        )
        pool = pool[
            ~pool.apply(
                lambda r: (str(r["artist"]), str(r["normalized_title"])) in pinned_keys,
                axis=1,
            )
        ].copy()

    priority = {"distributor_channels": 0, "official_channels": 1}
    if "source_label" in pool.columns:
        pool["_prio"] = pool["source_label"].map(lambda x: priority.get(str(x), 2))
    else:
        pool["_prio"] = 2
    pool = pool.sort_values(
        ["_prio", "quality_score", "view_count", "duration_sec"],
        ascending=[True, False, False, False],
    )
    pool = pool.drop_duplicates(subset=["artist", "normalized_title"], keep="first")

    if pinned_df.empty:
        out = pool.head(target).drop(columns=["_prio"], errors="ignore")
        return out.reset_index(drop=True)

    need = max(0, target - len(pinned_df))
    tail = pool.head(need).drop(columns=["_prio"], errors="ignore")
    out = pd.concat([pinned_df, tail], ignore_index=True)
    out = out.drop_duplicates(subset=["youtube_id"], keep="first")
    out = out.drop_duplicates(subset=["artist", "normalized_title"], keep="first")
    if len(out) < target:
        used_ids = set(out["youtube_id"].astype(str))
        used_keys = set(zip(out["artist"].astype(str), out["normalized_title"].astype(str)))
        extra = df[
            ~df["youtube_id"].astype(str).isin(used_ids)
            & ~df.apply(
                lambda r: (str(r["artist"]), str(r["normalized_title"])) in used_keys,
                axis=1,
            )
        ].copy()
        if "source_label" in extra.columns:
            extra["_prio"] = extra["source_label"].map(lambda x: priority.get(str(x), 2))
        else:
            extra["_prio"] = 2
        extra = extra.sort_values(
            ["_prio", "quality_score", "view_count", "duration_sec"],
            ascending=[True, False, False, False],
        )
        extra = extra.drop_duplicates(subset=["artist", "normalized_title"], keep="first")
        need_more = target - len(out)
        out = pd.concat([out, extra.head(need_more)], ignore_index=True)
    return out.head(target).reset_index(drop=True)


def build_catalog(
    limit: int,
    use_bootstrap: bool,
    *,
    output_csv: Path | None = None,
    merge_indexed: bool = True,
    channel_paths: list[Path] | None = None,
) -> pd.DataFrame:
    paths = get_paths()
    cfg = load_config()
    pipe = cfg["pipeline"]

    files = channel_paths or [paths.channels_file]
    df = scrape_catalog_pool(files, use_bootstrap=use_bootstrap)

    cache_path = paths.catalog_csv.parent / "release_year_cache.json"
    df = _apply_year_gate(df, pipe, cache_path)

    if merge_indexed:
        cap = limit if limit > 0 else 0
        if cap > 0:
            df = cap_catalog_exact(df, cap, paths)
        else:
            df = _merge_pinned_indexed_tracks(df, paths, 0)
    elif limit > 0:
        df = _sample_diverse_catalog(df, limit)

    out_path = output_csv or paths.catalog_csv
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    meta = {
        "n_rows": int(len(df)),
        "limit": limit,
        "n_source_channels": int(df["source_channel"].nunique()) if len(df) and "source_channel" in df.columns else 0,
        "segment_strategy": pipe.get("segment_strategy", "single"),
        "catalog_csv": str(out_path),
    }
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {len(df)} rows -> {out_path}")
    return df


def main() -> int:
    cfg = load_config()
    default_limit = int(cfg["pipeline"]["p0_limit"])
    ap = argparse.ArgumentParser(description="Scrape Sinhala catalog from official channels.")
    ap.add_argument("--limit", type=int, default=default_limit, help="Max catalog size.")
    ap.add_argument("--bootstrap-only", action="store_true", help="Use bootstrap CSV only.")
    args = ap.parse_args()
    build_catalog(limit=args.limit, use_bootstrap=not args.bootstrap_only)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
