"""Parallel yt-dlp downloads with staggered starts and rate-limit backoff."""

from __future__ import annotations

import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from lib.runtime import venv_python, ytdlp_base_args

RATE_LIMIT_MARKERS = (
    "429",
    "403",
    "too many requests",
    "confirm you're not a bot",
    "sign in to confirm",
    "this content isn't available",
)


@dataclass
class DownloadResult:
    youtube_id: str
    ok: bool
    skipped: bool = False
    rate_limited: bool = False
    error: str = ""


class DownloadRateLimiter:
    """Space out download starts; pause all workers after rate-limit errors."""

    def __init__(self, stagger_sec: float, pause_sec: float):
        self.stagger_sec = max(0.0, stagger_sec)
        self.pause_sec = max(1.0, pause_sec)
        self._lock = threading.Lock()
        self._last_start = 0.0
        self._pause_until = 0.0

    def wait_turn(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now < self._pause_until:
                time.sleep(self._pause_until - now)
                now = time.monotonic()
            gap = self.stagger_sec - (now - self._last_start)
            if gap > 0:
                time.sleep(gap)
            self._last_start = time.monotonic()

    def penalize(self) -> None:
        with self._lock:
            self._pause_until = max(self._pause_until, time.monotonic() + self.pause_sec)


def _yt_dlp_cmd(
    *,
    sleep_interval: float,
    max_sleep_interval: float,
    retries: int,
) -> list[str]:
    cmd = [str(venv_python()), "-m", "yt_dlp", *ytdlp_base_args()]
    if sleep_interval > 0:
        cmd += ["--sleep-interval", str(sleep_interval)]
        cmd += ["--max-sleep-interval", str(max(max_sleep_interval, sleep_interval))]
    if retries > 0:
        cmd += ["--retries", str(retries), "--fragment-retries", str(retries)]
    cmd.append("--no-progress")
    return cmd


def _is_rate_limited(stderr: str) -> bool:
    low = stderr.lower()
    return any(m.lower() in low for m in RATE_LIMIT_MARKERS)


def download_audio(
    youtube_id: str,
    out_path: Path,
    start_sec: int,
    duration_sec: int,
    audio_format: str,
    audio_quality: str,
    *,
    sleep_interval: float = 0.0,
    max_sleep_interval: float = 0.0,
    retries: int = 3,
) -> DownloadResult:
    if out_path.exists() and out_path.stat().st_size > 1000:
        return DownloadResult(youtube_id=youtube_id, ok=True, skipped=True)

    url = f"https://www.youtube.com/watch?v={youtube_id}"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_path.parent / ".tmp" / youtube_id
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_out = tmp_dir / f"{youtube_id}.%(ext)s"

    cmd = _yt_dlp_cmd(
        sleep_interval=sleep_interval,
        max_sleep_interval=max_sleep_interval,
        retries=retries,
    ) + [
        "-x",
        "--audio-format",
        audio_format,
        "--audio-quality",
        audio_quality,
        "--postprocessor-args",
        f"ffmpeg:-ss {start_sec} -t {duration_sec}",
        "-o",
        str(tmp_out),
        url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    err = (proc.stderr or proc.stdout or "").strip()

    if proc.returncode != 0:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return DownloadResult(
            youtube_id=youtube_id,
            ok=False,
            rate_limited=_is_rate_limited(err),
            error=err,
        )

    produced = next(tmp_dir.glob(f"{youtube_id}.*"), None)
    if produced is None:
        produced = next(tmp_dir.glob("*.*"), None)
    if produced is None or produced.stat().st_size < 1000:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return DownloadResult(youtube_id=youtube_id, ok=False, error="empty output")

    final = out_path.with_suffix(produced.suffix)
    if final.exists():
        final.unlink()
    produced.replace(final)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return DownloadResult(youtube_id=youtube_id, ok=final.exists())


def run_parallel_downloads(
    jobs: list[tuple[str, Path, int, int]],
    *,
    workers: int,
    stagger_sec: float,
    pause_sec: float,
    audio_format: str,
    audio_quality: str,
    sleep_interval: float,
    max_sleep_interval: float,
    retries: int,
    on_result: Callable[[DownloadResult, int, int], None] | None = None,
) -> tuple[int, int, int, int]:
    """Run download jobs; returns (ok, fail, skipped, rate_limited)."""
    if not jobs:
        return 0, 0, 0, 0

    limiter = DownloadRateLimiter(stagger_sec, pause_sec)
    ok = fail = skipped = rate_limited = 0
    total = len(jobs)

    def _run(job: tuple[str, Path, int, int]) -> DownloadResult:
        vid, out, start, dur = job
        limiter.wait_turn()
        result = download_audio(
            vid,
            out,
            start,
            dur,
            audio_format,
            audio_quality,
            sleep_interval=sleep_interval,
            max_sleep_interval=max_sleep_interval,
            retries=retries,
        )
        if result.rate_limited:
            limiter.penalize()
        return result

    workers = max(1, min(workers, len(jobs)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_run, job): job[0] for job in jobs}
        done = 0
        for fut in as_completed(futures):
            done += 1
            result = fut.result()
            if result.skipped:
                skipped += 1
            elif result.ok:
                ok += 1
            else:
                fail += 1
                if result.rate_limited:
                    rate_limited += 1
            if on_result:
                on_result(result, done, total)

    return ok, fail, skipped, rate_limited
