from __future__ import annotations

import re
import unicodedata

DROP_TITLE_PATTERNS = (
    "cover",
    "karaoke",
    "instrumental",
    "tribute",
    "reaction",
    "8d audio",
    "8d",
    "lyrics video",
    "lyric video",
    "with lyrics",
    "official lyrics",
    "sped up",
    "slowed",
    "nightcore",
    "remix",
    "mashup",
    "dj mix",
    "compilation",
    "nonstop",
    "non-stop",
    "video launch",
    "launch -",
    "mash-up",
    "mash up",
    "best of",
    "hits mix",
    "live at",
    "live performance",
    "live in",
    "live on",
    "live show",
    "live concert",
    "live session",
    "on stage",
    "stage performance",
    "(live)",
    " live ",
    " live|",
    "| live",
    "concert",
    "unplugged",
    "acoustic version",
    "acoustic cover",
    "episode",
    "vocalize",
    "kids studio",
    "semi finales",
    "present by",
    "explain os",
    ".mp4",
    "tv ",
    "surprise -",
    "unplugged session",
    "behind the scenes",
    "teaser",
    "trailer",
    "shorts",
    "#shorts",
    "interview",
    "podcast",
    "press launch",
    "press conference",
    "press meet",
    "vlog",
    "travel vlog",
    "q&a",
    " q and a",
    "speech",
    "vote of thanks",
    "funeral",
    "memorial",
    "shokiya",
    "ශෝක",
    "announcement",
    "rehearsal",
    "studio session",
    "making of",
    "dance challenge",
    "workout",
    "cooking",
    "recipe",
    "unboxing",
    "review",
    "tutorial",
    "how to",
    "explained",
    "documentary",
    "news",
    "talk show",
    "tv program",
    "tv programme",
    "album launch",
    "song launch",
    "fashion film",
    "රහස",
    "fake )",
    "promo",
    "promotional",
    "hiru unplugged",
    "derana",
    "sa prasangaya",
    " christmas with ",
    "son by ",  # e.g. "song by Kapuge's son"
    "daughter of",
    "full album",
    "album songs",
    "all songs",
    "song collection",
    "songs collection",
    "mega mix",
    "medley",
    "mixtape",
    "playlist",
    "continuous",
    "non stop",
    "non-stop",
    "hour mix",
    "hours mix",
    "minute mix",
    "minutes mix",
)

# Multi-track uploads / merged compilations (keep individual song videos only).
MULTI_TRACK_TITLE_RE = re.compile(
    r"\b("
    r"\d+\s*(songs?|tracks?|hits|videos)|"
    r"(full|complete)\s+album|"
    r"album\s+(songs|tracks)|"
    r"all\s+(songs|tracks|hits)|"
    r"continuous\s+play|"
    r"jukebox|"
    r"සංගීත\s*එකතුව|"
    r"ගීත\s*\d+\s*ක්"
    r")\b",
    re.I,
)

DROP_CHANNEL_PATTERNS = (
    "covers",
    "karaoke",
    "tribute",
    "reaction",
    "lyrics",
    "8d",
    "remix",
    "dj",
    "mix channel",
    "live",
    "unplugged",
)

# Positive signals for studio/official releases on artist-run channels.
OFFICIAL_RELEASE_PATTERNS = (
    "official music video",
    "official video",
    "official audio",
    "official visualizer",
    "official lyrical video",
    "official lyric video",
    "official mv",
    "music video",
)

# Regex for live/non-studio markers that appear in many title formats.
LIVE_TITLE_RE = re.compile(
    r"\b("
    r"live|unplugged|concert|on\s+stage|acoustic\s+version|"
    r"performance|session|hiru\s+unplugged|derana\s+unplugged|"
    r"sa\s+prasangaya|christmas\s+with"
    r")\b",
    re.I,
)

TITLE_CLEAN_RE = re.compile(
    r"\(?(official\s*(video|audio|music\s*video|mv)?|lyrics|audio|video|hd|4k)\)?",
    re.I,
)


def normalize_title(title: str) -> str:
    t = unicodedata.normalize("NFKC", title or "").lower().strip()
    t = TITLE_CLEAN_RE.sub("", t)
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def is_topic_channel(channel: str) -> bool:
    return "- topic" in (channel or "").lower()


def has_official_release_tag(title: str) -> bool:
    t = (title or "").lower()
    return any(p in t for p in OFFICIAL_RELEASE_PATTERNS)


def is_multi_track_upload(title: str) -> bool:
    """Reject obvious multi-song merges / mega uploads."""
    return bool(MULTI_TRACK_TITLE_RE.search(title or ""))


def should_drop(title: str, channel: str) -> bool:
    hay = f"{title} {channel}".lower()
    for pat in DROP_TITLE_PATTERNS:
        if pat in hay:
            return True
    if is_multi_track_upload(title):
        return True
    if LIVE_TITLE_RE.search(title or ""):
        return True
    ch = (channel or "").lower()
    for pat in DROP_CHANNEL_PATTERNS:
        if pat in ch:
            return True
    return False


def is_studio_original(title: str, channel: str, *, strict: bool = True) -> bool:
    """Return True when a row looks like a studio/official release, not live or non-music.

    Rules (P0 — metadata only):
    - Always reject should_drop() matches (live, covers, speeches, etc.).
    - YouTube Topic feeds: studio masters; accept if title has no live markers.
    - Artist channels (strict=True): require an official-release tag in the title.
    - Artist channels (strict=False): allow untagged uploads if not dropped above.
    """
    if should_drop(title, channel):
        return False

    if is_topic_channel(channel):
        return not bool(LIVE_TITLE_RE.search(title or ""))

    if has_official_release_tag(title):
        return True

    return not strict


def duration_ok(duration_sec: float | int | None, min_sec: int, max_sec: int) -> bool:
    if duration_sec is None:
        return False
    try:
        d = float(duration_sec)
    except (TypeError, ValueError):
        return False
    return min_sec <= d <= max_sec
