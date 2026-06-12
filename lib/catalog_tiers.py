from __future__ import annotations

import pandas as pd

from .catalog_filters import is_studio_original, is_topic_channel


def is_handle_channel(source_channel: str) -> bool:
    return "/@" in (source_channel or "")


def passes_tier(title: str, channel: str, tier: str, *, strict_studio: bool) -> bool:
    if tier == "core":
        return is_studio_original(title, channel, strict=True)
    if tier == "extended":
        if is_topic_channel(channel):
            return is_studio_original(title, channel, strict=True)
        return is_studio_original(title, channel, strict=False)
    return is_studio_original(title, channel, strict=strict_studio)


def apply_tier_passes(df: pd.DataFrame, tier_cfg: dict, *, strict_default: bool) -> pd.DataFrame:
    """Tag rows with quality_tier from ordered tier passes (core first, then extended)."""
    if df.empty:
        return df

    out = df.copy()
    out["quality_tier"] = pd.NA
    order = [k for k in ("core", "extended") if k in tier_cfg] or ["core"]

    remaining = out.index
    for tier in order:
        cfg = tier_cfg.get(tier, {})
        strict = bool(cfg.get("strict_studio_original", strict_default))
        for idx in list(remaining):
            row = out.loc[idx]
            if passes_tier(
                str(row.get("title", "")),
                str(row.get("channel", "")),
                tier,
                strict_studio=strict,
            ):
                out.at[idx, "quality_tier"] = tier
        remaining = out.index[out["quality_tier"].isna()]

    return out[out["quality_tier"].notna()].copy()
