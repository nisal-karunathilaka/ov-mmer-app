from __future__ import annotations


def segment_start_times(
    duration_sec: float | int | None,
    positions: list[float],
    clip_dur: float,
) -> list[int]:
    """Return start times (seconds) for fixed proportional 15s windows."""
    d = float(duration_sec or 0)
    if d <= clip_dur:
        return [0]

    starts: list[int] = []
    for pos in positions:
        center = float(pos) * d
        start = int(max(0.0, min(center - clip_dur / 2.0, d - clip_dur)))
        starts.append(start)

    # Drop near-duplicate windows (< 5s apart).
    deduped: list[int] = []
    for start in sorted(starts):
        if not deduped or start - deduped[-1] >= 5:
            deduped.append(start)
    return deduped or [0]


def compute_download_window(
    duration_sec: float | int | None,
    positions: list[float],
    clip_dur: float,
    max_duration_sec: int,
    mode: str = "segment_span",
) -> tuple[int, int]:
    """Return (start_sec, duration_sec) for yt-dlp/ffmpeg audio extract."""
    cap = int(max_duration_sec)
    if mode != "segment_span" or not duration_sec:
        return 0, cap

    d = float(duration_sec)
    starts = segment_start_times(d, positions, clip_dur)
    if not starts:
        return 0, min(cap, int(d) or cap)

    start = min(starts)
    end = min(d, max(starts) + clip_dur)
    span = int(max(clip_dur, end - start))
    return start, min(span, cap)
