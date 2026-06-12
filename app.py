from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.cloud_assets import ensure_index
from lib.inference import encode_query, load_query_encoder
from lib.paths import get_paths, load_config
from lib.retrieval_charts import build_catalog_context, build_rank_curve
from lib.search import SearchResult, catalog_similarities, load_index, score_percentile, search
from lib.theme import PAL, app_css


def _player_html(
    video_ids: list[str],
    height: int = 220,
    autoplay: bool = False,
    start_index: int = 0,
) -> str:
    ids_json = json.dumps(video_ids)
    autoplay_js = "true" if autoplay else "false"
    start_index = max(0, min(start_index, len(video_ids) - 1)) if video_ids else 0
    return f"""
<!DOCTYPE html>
<html>
<head>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    body {{ margin: 0; font-family: "DM Sans", system-ui, sans-serif; background: {PAL.space_indigo}; color: #fff; }}
    #wrap {{ width: 100%; max-width: 100%; border-radius: 12px; overflow: hidden; }}
    #player {{ width: 100%; aspect-ratio: 16/9; max-height: {height}px; }}
    #status {{ padding: 0.55rem 0.85rem; font-size: 0.84rem; color: {PAL.periwinkle}; background: {PAL.space_indigo}; }}
  </style>
</head>
<body>
  <div id="wrap">
    <div id="player"></div>
    <div id="status">Loading player…</div>
  </div>
  <script>
    const queue = {ids_json};
    const autoplay = {autoplay_js};
    let player = null;
    let idx = {start_index};

    function loadApi() {{
      if (window.YT && window.YT.Player) {{ createPlayer(); return; }}
      const tag = document.createElement('script');
      tag.src = 'https://www.youtube.com/iframe_api';
      document.head.appendChild(tag);
      window.onYouTubeIframeAPIReady = createPlayer;
    }}

    function createPlayer() {{
      if (!queue.length) {{
        document.getElementById('status').textContent = 'No tracks in queue.';
        return;
      }}
      player = new YT.Player('player', {{
        height: '100%',
        width: '100%',
        videoId: queue[idx],
        playerVars: {{ autoplay: autoplay ? 1 : 0, playsinline: 1, rel: 0, modestbranding: 1 }},
        events: {{ onReady: onReady, onStateChange: onStateChange }},
      }});
      document.getElementById('status').textContent = 'Now playing ' + (idx + 1) + ' / ' + queue.length;
    }}

    function onReady(e) {{
      if (autoplay) e.target.playVideo();
      else document.getElementById('status').textContent = 'Tap a result below to play.';
    }}

    function onStateChange(e) {{
      if (e.data === YT.PlayerState.ENDED && idx + 1 < queue.length) {{
        idx += 1;
        player.loadVideoById(queue[idx]);
        document.getElementById('status').textContent = 'Now playing ' + (idx + 1) + ' / ' + queue.length;
      }}
    }}
    loadApi();
  </script>
</body>
</html>
"""


def _thumbnail_url(youtube_id: str) -> str:
    return f"https://img.youtube.com/vi/{youtube_id}/mqdefault.jpg"


def _match_bar_html(score: float, max_score: float, min_score: float) -> str:
    span = max(max_score - min_score, 1e-6)
    pct = max(8.0, min(100.0, ((score - min_score) / span) * 100.0))
    return (
        f'<div class="match-row">'
        f'<div class="match-track"><div class="match-fill" style="width:{pct:.1f}%;"></div></div>'
        f'<span class="match-score">{score:.3f}</span>'
        f"</div>"
    )


def _render_result_row(
    result: SearchResult,
    *,
    max_score: float,
    min_score: float,
    playing_id: str | None,
) -> None:
    is_playing = result.youtube_id == playing_id
    border = f"border-color:{PAL.vibrant_coral};" if is_playing else ""
    safe_title = html.escape(result.title)
    safe_artist = html.escape(result.artist)
    bar = _match_bar_html(result.score, max_score, min_score)

    with st.container(border=True):
        c_thumb, c_body, c_play = st.columns([0.14, 0.72, 0.14], gap="small")
        with c_thumb:
            st.image(_thumbnail_url(result.youtube_id), use_container_width=True)
        with c_body:
            st.markdown(
                f'<div style="{border}">'
                f'<div class="result-title">#{result.rank} · {safe_title}</div>'
                f'<div class="result-meta">{safe_artist}</div>'
                f"{bar}"
                f"</div>",
                unsafe_allow_html=True,
            )
        with c_play:
            st.markdown("<div style='height:1.6rem'></div>", unsafe_allow_html=True)
            if st.button("▶ Play", key=f"play_{result.youtube_id}", use_container_width=True):
                st.session_state.queue = [x.youtube_id for x in st.session_state.results if x.rank >= result.rank]
                st.session_state.play_from_index = 0
                st.session_state.should_autoplay = True
                st.session_state.playing_id = result.youtube_id
                st.rerun()


@st.cache_resource
def _load_index_bundle():
    paths = get_paths()
    return load_index(paths.index_npz)


@st.cache_resource
def _load_encoder():
    return load_query_encoder()


def _read_examples() -> list[str]:
    paths = get_paths()
    if paths.query_bank.exists():
        lines = [ln.strip() for ln in paths.query_bank.read_text(encoding="utf-8").splitlines()]
        return [ln for ln in lines if ln]
    return ["calm rainy evening with tea", "joyful dance track with sparkling mood"]


def main() -> None:
    cfg = load_config()
    paths = get_paths()
    app_cfg = cfg["app"]

    st.set_page_config(
        page_title=app_cfg["title"],
        page_icon="🎵",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(app_css(), unsafe_allow_html=True)

    try:
        ensure_index()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    meta, embeddings = _load_index_bundle()
    encoder = _load_encoder()
    examples = _read_examples()
    top_k = int(app_cfg.get("top_k_default", 10))
    n_tracks = len(meta)

    if "queue" not in st.session_state:
        st.session_state.queue = []
    if "results" not in st.session_state:
        st.session_state.results = []
    if "catalog_scores" not in st.session_state:
        st.session_state.catalog_scores = None
    if "last_query" not in st.session_state:
        st.session_state.last_query = ""
    if "search_text" not in st.session_state:
        st.session_state.search_text = ""
    if "should_autoplay" not in st.session_state:
        st.session_state.should_autoplay = False
    if "play_from_index" not in st.session_state:
        st.session_state.play_from_index = 0
    if "playing_id" not in st.session_state:
        st.session_state.playing_id = None

    st.markdown(
        f'<div class="hero">'
        f'<h1>{html.escape(app_cfg["title"])}</h1>'
        f"<p>Describe your mood in English — the model ranks Sinhala tracks by "
        f"<strong>semantic audio similarity</strong> (open-vocabulary retrieval).</p>"
        f'<span class="stat-pill">{n_tracks:,} tracks</span>'
        f'<span class="stat-pill">Audio-only CLAP</span>'
        f'<span class="stat-pill">SBERT queries</span>'
        f"</div>",
        unsafe_allow_html=True,
    )

    if pending := st.session_state.pop("pending_search", None):
        st.session_state.search_text = pending
        st.session_state.should_autoplay = True

    st.markdown('<div class="section-label">Search</div>', unsafe_allow_html=True)
    with st.form("search_form", clear_on_submit=False):
        col_input, col_btn = st.columns([6.5, 1.35], gap="small", vertical_alignment="bottom")
        with col_input:
            query = st.text_input(
                "How do you feel?",
                key="search_text",
                placeholder="e.g. calm rainy evening with tea",
                label_visibility="collapsed",
            )
        with col_btn:
            submitted = st.form_submit_button(
                "Search mood",
                use_container_width=True,
                type="primary",
            )

    st.caption("Example open-vocabulary queries from the query bank")
    chip_cols = st.columns(5)
    for i, ex in enumerate(examples[:10]):
        with chip_cols[i % 5]:
            if st.button(ex, key=f"chip_{i}", use_container_width=True):
                st.session_state.pending_search = ex
                st.session_state.run_search = True
                st.session_state.should_autoplay = True
                st.rerun()

    active_query = ""
    if submitted and query.strip():
        active_query = query.strip()
    elif st.session_state.pop("run_search", False) and st.session_state.search_text.strip():
        active_query = st.session_state.search_text.strip()

    if active_query:
        qvec = encode_query(encoder, active_query)
        all_scores = catalog_similarities(qvec, embeddings)
        results = search(qvec, meta, embeddings, top_k=top_k)
        st.session_state.results = results
        st.session_state.catalog_scores = all_scores
        st.session_state.queue = [r.youtube_id for r in results]
        st.session_state.last_query = active_query
        st.session_state.play_from_index = 0
        st.session_state.playing_id = results[0].youtube_id if results else None
        if submitted:
            st.session_state.should_autoplay = True
    elif submitted:
        st.warning("Enter a mood query first.")

    results: list[SearchResult] = st.session_state.results
    catalog_scores = st.session_state.catalog_scores

    if st.session_state.last_query and results:
        top = results[0]
        pct = score_percentile(top.score, catalog_scores) if catalog_scores is not None else 0.0
        median = float(np.median(catalog_scores)) if catalog_scores is not None else 0.0
        st.markdown(
            f'<div class="query-banner">'
            f'<div class="query-text">“{html.escape(st.session_state.last_query)}”</div>'
            f'<div class="query-context">'
            f"#1 match · cosine {top.score:.3f} · stronger than {pct:.0f}% of catalog "
            f"(median {median:.3f})"
            f"</div></div>",
            unsafe_allow_html=True,
        )

    col_player, col_charts = st.columns([1.05, 1], gap="large")

    with col_player:
        st.markdown('<div class="section-label">Now playing</div>', unsafe_allow_html=True)
        queue = st.session_state.queue
        autoplay = st.session_state.pop("should_autoplay", False)
        start_index = int(st.session_state.get("play_from_index", 0))
        if queue:
            components.html(
                _player_html(queue, autoplay=autoplay, start_index=start_index),
                height=280,
                scrolling=False,
            )
        else:
            st.info("Search for a mood or pick a result below to start playback.")

    with col_charts:
        if results and catalog_scores is not None:
            c1, c2 = st.columns(2)
            with c1:
                st.plotly_chart(build_rank_curve(results), use_container_width=True)
            with c2:
                st.plotly_chart(
                    build_catalog_context(catalog_scores, results),
                    use_container_width=True,
                )
        else:
            st.markdown(
                '<div style="border:1px dashed #e5e7eb;border-radius:12px;padding:2rem 1rem;'
                'text-align:center;color:#6b7280;font-size:0.9rem;">'
                "Retrieval charts appear here after you search — rank vs similarity and catalog context."
                "</div>",
                unsafe_allow_html=True,
            )

    if results:
        st.markdown('<div class="section-label">Top matches</div>', unsafe_allow_html=True)
        scores = [r.score for r in results]
        max_score, min_score = max(scores), min(scores)
        playing_id = st.session_state.playing_id
        if not playing_id and st.session_state.queue:
            playing_id = st.session_state.queue[0]
        for r in results:
            _render_result_row(
                r,
                max_score=max_score,
                min_score=min_score,
                playing_id=playing_id,
            )

        if st.button("Play all from #1", use_container_width=False):
            st.session_state.queue = [r.youtube_id for r in results]
            st.session_state.play_from_index = 0
            st.session_state.should_autoplay = True
            st.session_state.playing_id = results[0].youtube_id
            st.rerun()

    st.markdown(
        f'<div class="footer-note">'
        f"Open-vocabulary retrieval demo ({n_tracks:,} Sinhala tracks). "
        f"Queries encoded with SBERT; audio indexed with CLAP tri-segment + student fusion. "
        f"Match scores are cosine similarities in the shared embedding space."
        f"</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
