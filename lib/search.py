from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SearchResult:
    youtube_id: str
    title: str
    artist: str
    score: float
    rank: int


def load_index(index_path) -> tuple[pd.DataFrame, np.ndarray]:
    data = np.load(index_path, allow_pickle=True)
    meta = pd.DataFrame(
        {
            "youtube_id": data["youtube_ids"].astype(str),
            "title": data["titles"].astype(str),
            "artist": data["artists"].astype(str),
        }
    )
    embeddings = data["embeddings"].astype(np.float32)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-8, None)
    embeddings = embeddings / norms
    return meta, embeddings


def _normalize_query(query_vec: np.ndarray) -> np.ndarray:
    q = query_vec.astype(np.float32)
    return q / max(float(np.linalg.norm(q)), 1e-8)


def catalog_similarities(query_vec: np.ndarray, embeddings: np.ndarray) -> np.ndarray:
    """Cosine similarity between query and every indexed track."""
    return embeddings @ _normalize_query(query_vec)


def score_percentile(score: float, all_scores: np.ndarray) -> float:
    """Share of catalog tracks with strictly lower similarity than `score`."""
    if all_scores.size == 0:
        return 0.0
    return float((all_scores < score).mean() * 100.0)


def search(
    query_vec: np.ndarray,
    meta: pd.DataFrame,
    embeddings: np.ndarray,
    top_k: int = 10,
) -> list[SearchResult]:
    scores = catalog_similarities(query_vec, embeddings)
    order = np.argsort(-scores)
    out: list[SearchResult] = []
    for rank, idx in enumerate(order[:top_k], start=1):
        row = meta.iloc[int(idx)]
        out.append(
            SearchResult(
                youtube_id=str(row["youtube_id"]),
                title=str(row["title"]),
                artist=str(row["artist"]),
                score=float(scores[int(idx)]),
                rank=rank,
            )
        )
    return out
