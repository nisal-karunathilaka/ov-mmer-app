from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def index_exists(index_path: Path) -> bool:
    return index_path.is_file() and index_path.stat().st_size > 0


def indexed_youtube_ids(index_path: Path) -> set[str]:
    if not index_exists(index_path):
        return set()
    data = np.load(index_path, allow_pickle=True)
    return {str(v) for v in data["youtube_ids"].astype(str)}


def load_index_arrays(index_path: Path) -> dict[str, np.ndarray] | None:
    if not index_exists(index_path):
        return None
    data = np.load(index_path, allow_pickle=True)
    return {
        "youtube_ids": data["youtube_ids"].astype(str),
        "titles": data["titles"].astype(str),
        "artists": data["artists"].astype(str),
        "embeddings": data["embeddings"].astype(np.float32),
    }


def index_as_catalog_rows(index_path: Path) -> pd.DataFrame:
    arrays = load_index_arrays(index_path)
    if arrays is None:
        return pd.DataFrame()
    return pd.DataFrame(
        {
            "youtube_id": arrays["youtube_ids"],
            "title": arrays["titles"],
            "artist": arrays["artists"],
        }
    )


def catalog_rows_for_ids(
    youtube_ids: set[str],
    catalog_csv: Path,
    index_path: Path,
) -> pd.DataFrame:
    """Prefer full catalog metadata; fall back to index title/artist."""
    if not youtube_ids:
        return pd.DataFrame()

    by_id: dict[str, dict] = {}
    if catalog_csv.is_file():
        existing = pd.read_csv(catalog_csv)
        for _, row in existing.iterrows():
            vid = str(row["youtube_id"])
            if vid in youtube_ids:
                by_id[vid] = row.to_dict()

    missing = youtube_ids - set(by_id)
    if missing:
        for _, row in index_as_catalog_rows(index_path).iterrows():
            vid = str(row["youtube_id"])
            if vid in missing:
                by_id[vid] = row.to_dict()

    if not by_id:
        return pd.DataFrame()
    return pd.DataFrame(by_id.values())


def filter_index_arrays(
    arrays: dict[str, np.ndarray],
    keep_ids: set[str],
) -> dict[str, np.ndarray]:
    keep = {str(v) for v in keep_ids}
    idxs = [i for i, vid in enumerate(arrays["youtube_ids"]) if str(vid) in keep]
    if not idxs:
        raise ValueError("No index rows left after filter.")
    return {
        "youtube_ids": arrays["youtube_ids"][idxs],
        "titles": arrays["titles"][idxs],
        "artists": arrays["artists"][idxs],
        "embeddings": arrays["embeddings"][idxs],
    }


def write_index(path: Path, arrays: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        youtube_ids=arrays["youtube_ids"],
        titles=arrays["titles"],
        artists=arrays["artists"],
        embeddings=arrays["embeddings"],
    )


def merge_index_arrays(
    existing: dict[str, np.ndarray] | None,
    new_ids: list[str],
    new_titles: list[str],
    new_artists: list[str],
    new_embeddings: list[np.ndarray],
) -> dict[str, np.ndarray]:
    if existing is None:
        if not new_ids:
            raise ValueError("No embeddings to write.")
        return {
            "youtube_ids": np.array(new_ids, dtype=object),
            "titles": np.array(new_titles, dtype=object),
            "artists": np.array(new_artists, dtype=object),
            "embeddings": np.stack(new_embeddings).astype(np.float32),
        }

    seen = {str(v) for v in existing["youtube_ids"]}
    ids = list(existing["youtube_ids"])
    titles = list(existing["titles"])
    artists = list(existing["artists"])
    embeddings = [existing["embeddings"][i] for i in range(len(ids))]

    for vid, title, artist, emb in zip(new_ids, new_titles, new_artists, new_embeddings):
        if vid in seen:
            continue
        seen.add(vid)
        ids.append(vid)
        titles.append(title)
        artists.append(artist)
        embeddings.append(emb)

    return {
        "youtube_ids": np.array(ids, dtype=object),
        "titles": np.array(titles, dtype=object),
        "artists": np.array(artists, dtype=object),
        "embeddings": np.stack(embeddings).astype(np.float32),
    }
