"""Catalog export helpers for song-list and catalog-10k builders."""

from __future__ import annotations

import pandas as pd

from lib.catalog_filters import duration_ok

EXPORT_COLUMNS = [
    "youtube_id",
    "youtube_url",
    "title",
    "artist",
    "channel",
    "release_year",
    "release_year_source",
    "quality_tier",
    "duration_sec",
    "duration_min",
    "view_count",
    "source_channel",
    "normalized_title",
    "quality_score",
    "already_indexed",
    "download_status",
]


def prepare_export(df: pd.DataFrame, indexed: set[str], pipe: dict) -> pd.DataFrame:
    out = df.copy()
    out["youtube_url"] = "https://www.youtube.com/watch?v=" + out["youtube_id"].astype(str)
    out["duration_min"] = (out["duration_sec"].astype(float) / 60.0).round(2)
    out["already_indexed"] = out["youtube_id"].astype(str).isin(indexed)
    min_d = int(pipe["min_duration_sec"])
    max_d = int(pipe["max_duration_sec"])

    def status(row) -> str:
        vid = str(row["youtube_id"])
        if vid in indexed:
            return "indexed"
        if not duration_ok(row.get("duration_sec"), min_d, max_d):
            return "duration_out_of_range"
        return "pending_download"

    out["download_status"] = out.apply(status, axis=1)
    for col in EXPORT_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    return out[EXPORT_COLUMNS]
