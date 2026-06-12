"""Plotly charts for open-vocabulary retrieval (cosine similarity)."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from lib.search import SearchResult
from lib.theme import PAL


def build_rank_curve(results: list[SearchResult]) -> go.Figure:
    """Rank vs cosine similarity for top-k matches."""
    ranks = [r.rank for r in results]
    scores = [r.score for r in results]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ranks,
            y=scores,
            mode="lines+markers",
            name="Top matches",
            line=dict(color=PAL.vibrant_coral, width=2.5),
            marker=dict(size=9, color=PAL.vibrant_coral, line=dict(width=1.5, color=PAL.space_indigo)),
            hovertemplate="Rank %{x}<br>Similarity %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_white",
        height=220,
        margin=dict(l=8, r=8, t=32, b=8),
        title=dict(text="Retrieval curve", font=dict(size=13, color=PAL.space_indigo)),
        xaxis=dict(title="Rank", dtick=1, gridcolor="rgba(0,0,0,0.06)"),
        yaxis=dict(title="Cosine similarity", gridcolor="rgba(0,0,0,0.06)"),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#fff",
    )
    return fig


def build_catalog_context(
    all_scores: np.ndarray,
    results: list[SearchResult],
    *,
    bins: int = 40,
) -> go.Figure:
    """Histogram of catalog similarities with top match marker."""
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=all_scores,
            nbinsx=bins,
            name="Catalog",
            marker=dict(color=PAL.periwinkle, line=dict(width=0)),
            opacity=0.9,
            hovertemplate="Similarity %{x:.3f}<br>Count %{y}<extra></extra>",
        )
    )
    if results:
        top = results[0].score
        fig.add_vline(
            x=top,
            line=dict(color=PAL.vibrant_coral, width=2.5),
            annotation=dict(
                text=f"#1 · {top:.3f}",
                font=dict(size=10, color=PAL.space_indigo),
                bgcolor="rgba(255,255,255,0.85)",
            ),
        )
        if len(results) > 1:
            fig.add_vline(
                x=results[-1].score,
                line=dict(color=PAL.light_caramel, width=1.5, dash="dot"),
                annotation=dict(
                    text=f"#{len(results)} · {results[-1].score:.3f}",
                    font=dict(size=9, color=PAL.dusty_grape),
                    bgcolor="rgba(255,255,255,0.85)",
                ),
            )
    fig.update_layout(
        template="plotly_white",
        height=220,
        margin=dict(l=8, r=8, t=32, b=8),
        title=dict(text="Catalog context", font=dict(size=13, color=PAL.space_indigo)),
        xaxis=dict(title="Cosine similarity", gridcolor="rgba(0,0,0,0.06)"),
        yaxis=dict(title="Tracks", gridcolor="rgba(0,0,0,0.06)"),
        barmode="overlay",
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#fff",
    )
    return fig
