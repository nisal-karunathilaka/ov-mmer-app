from __future__ import annotations

import json
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .catalog_filters import has_official_release_tag, is_topic_channel, normalize_title
from .runtime import venv_python, ytdlp_base_args

COMPILATION_ALBUM_RE = re.compile(
    r"\b("
    r"best\s+of|greatest\s+hits|gold\s+collection|platinum|anthology|"
    r"collection|vol\.?\s*\d+|volume\s*\d+|hits\s+mix|super\s+hits|"
    r"remaster|re-master|reissue|re-issue|deluxe|anniversary|"
    r"සංග්‍රහ|එකතු|හොඳම"
    r")\b",
    re.I,
)

TITLE_YEAR_RE = re.compile(r"\b(19[6-9]\d|20\d{2})\b")

COPYRIGHT_YEAR_RE = re.compile(r"℗\s*(\d{4})")

USER_AGENT = "OV-MMER-APP/1.0 (thesis demo; contact: local)"


def parse_artist_from_row(title: str, channel: str, artist: str | None = None) -> str:
    if artist and str(artist).strip() and str(artist).lower() not in {"nan", "none"}:
        name = str(artist).strip()
    else:
        name = str(channel or "").strip()

    name = re.sub(r"\s*-\s*topic\s*$", "", name, flags=re.I).strip()
    name = re.sub(r"\s*\|\s*official\s*$", "", name, flags=re.I).strip()
    name = re.sub(r"\s+official\s*$", "", name, flags=re.I).strip()

    if is_topic_channel(channel) or is_topic_channel(name):
        return name.replace(" - Topic", "").strip()

    if "|" in title:
        left = title.split("|", 1)[0].strip()
        if left and len(left) < 80:
            return left
    if " - " in title:
        left = title.split(" - ", 1)[0].strip()
        if left and len(left) < 80:
            return left
    return name or str(channel or "").strip()


def parse_track_from_row(title: str, artist: str) -> str:
    t = title or ""
    if "|" in t:
        parts = [p.strip() for p in t.split("|") if p.strip()]
        if len(parts) >= 2:
            mid = parts[1]
            if mid.lower() not in {"official music video", "official video", "official audio"}:
                return mid
    if " - " in t:
        right = t.split(" - ", 1)[1].strip()
        right = re.sub(r"\s*\|\s*official.*$", "", right, flags=re.I)
        if right:
            return right
    cleaned = re.sub(re.escape(artist), "", t, flags=re.I).strip(" -|")
    return cleaned or t


def is_compilation_album(album: str | None, title: str | None = None) -> bool:
    hay = f"{album or ''} {title or ''}"
    return bool(COMPILATION_ALBUM_RE.search(hay))


def parse_year_from_title(title: str) -> int | None:
    matches = TITLE_YEAR_RE.findall(title or "")
    if not matches:
        return None
    years = [int(y) for y in matches if 1900 <= int(y) <= 2099]
    if not years:
        return None
    # Prefer plausible original-release decades over upload-ish recent years in brackets.
    plausible = [y for y in years if y <= 2026]
    return min(plausible) if plausible else years[0]


def _musicbrainz_year(artist: str, track: str) -> int | None:
    query = f'recording:"{track}" AND artist:"{artist}"'
    url = (
        "https://musicbrainz.org/ws/2/recording?"
        + urllib.parse.urlencode({"query": query, "fmt": "json", "limit": 5})
    )
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None

    best: int | None = None
    track_norm = normalize_title(track)
    artist_l = artist.lower()
    for rec in payload.get("recordings", []):
        rec_title = normalize_title(rec.get("title", ""))
        credits = [c.get("name", "").lower() for c in rec.get("artist-credit", [])]
        if track_norm and track_norm not in rec_title and rec_title not in track_norm:
            continue
        if credits and not any(artist_l in c or c in artist_l for c in credits):
            continue
        date = rec.get("first-release-date") or ""
        if len(date) >= 4 and date[:4].isdigit():
            year = int(date[:4])
            if best is None or year < best:
                best = year
    return best


def fetch_youtube_music_meta(youtube_id: str) -> dict:
    cmd = [
        str(venv_python()),
        "-m",
        "yt_dlp",
        *ytdlp_base_args(),
        "--dump-json",
        "--skip-download",
        f"https://www.youtube.com/watch?v={youtube_id}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {}


def resolve_release_year(
    *,
    youtube_id: str,
    title: str,
    channel: str,
    artist: str | None = None,
    yt_meta: dict | None = None,
    use_musicbrainz: bool = True,
) -> tuple[int | None, str]:
    """Return (release_year, source). None means unknown — exclude under strict cutoff."""
    artist_name = parse_artist_from_row(title, channel, artist)
    track_name = parse_track_from_row(title, artist_name)

    title_year = parse_year_from_title(title)
    if title_year is not None:
        return title_year, "title"

    meta = yt_meta if yt_meta is not None else fetch_youtube_music_meta(youtube_id)
    album = str(meta.get("album") or "")
    try:
        yt_year_int = int(meta.get("release_year")) if meta.get("release_year") is not None else None
    except (TypeError, ValueError):
        yt_year_int = None

    if yt_year_int is not None and not is_compilation_album(album, title):
        return yt_year_int, "youtube_album"

    desc = str(meta.get("description") or "")
    if desc and not is_compilation_album(album, title):
        m = COPYRIGHT_YEAR_RE.search(desc)
        if m:
            return int(m.group(1)), "youtube_description"

    if use_musicbrainz:
        mb_year = _musicbrainz_year(artist_name, track_name)
        if mb_year is not None:
            return mb_year, "musicbrainz"
        time.sleep(1.05)

    upload_date = str(meta.get("upload_date") or "")
    if (
        len(upload_date) >= 4
        and upload_date[:4].isdigit()
        and has_official_release_tag(title)
        and not is_topic_channel(channel)
        and not album
        and yt_year_int is None
    ):
        return int(upload_date[:4]), "youtube_mv_upload"

    if yt_year_int is not None and is_compilation_album(album, title):
        return None, "compilation_unknown_original"

    return None, "unknown"


def load_year_cache(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def save_year_cache(path: Path, cache: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2), encoding="utf-8")


def release_year_ok(
    year: int | None,
    *,
    min_year: int,
    require_known: bool = True,
) -> bool:
    if year is None:
        return not require_known
    return year >= min_year
