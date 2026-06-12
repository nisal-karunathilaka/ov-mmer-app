"""OV-MMer brand palette (aligned with OV-MMER-PRODUCTION reports)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Palette:
    periwinkle: str = "#c4d1fe"
    salmon: str = "#ff977e"
    vibrant_coral: str = "#ff6658"
    light_caramel: str = "#ffbd83"
    tangerine_dream: str = "#ff9e6b"
    space_indigo: str = "#2a2d4c"
    dusty_grape: str = "#4e4e70"
    almond_silk: str = "#ffd2c2"
    ink: str = "#222222"
    paper: str = "#faf8f6"
    muted: str = "#6b7280"

    # Thesis Fig. 4.3 quadrant fills (VA scatter)
    quad_happy: str = "#0d47a1"
    quad_angry: str = "#b71c1c"
    quad_sad: str = "#4527a0"
    quad_relaxed: str = "#1b5e20"


QUAD_COLORS = {
    "happy": Palette.quad_happy,
    "angry": Palette.quad_angry,
    "sad": Palette.quad_sad,
    "relaxed": Palette.quad_relaxed,
}

PAL = Palette()


def app_css() -> str:
    return f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700;1,9..40,400&display=swap');

  :root {{
    --ov-indigo: {PAL.space_indigo};
    --ov-coral: {PAL.vibrant_coral};
    --ov-caramel: {PAL.light_caramel};
    --ov-periwinkle: {PAL.periwinkle};
    --ov-paper: {PAL.paper};
    --ov-ink: {PAL.ink};
    --ov-muted: {PAL.muted};
  }}

  html, body, [class*="css"] {{
    font-family: "DM Sans", system-ui, -apple-system, sans-serif;
  }}

  .block-container {{
    padding-top: 1.1rem;
    padding-bottom: 2rem;
    max-width: 1180px;
  }}

  header[data-testid="stHeader"] {{
    background: linear-gradient(135deg, {PAL.space_indigo} 0%, #3d4168 100%);
  }}

  .hero {{
    background: linear-gradient(135deg, {PAL.space_indigo} 0%, #434770 55%, {PAL.dusty_grape} 100%);
    color: #fff;
    border-radius: 16px;
    padding: 1.25rem 1.35rem 1.1rem;
    margin-bottom: 1rem;
    box-shadow: 0 8px 28px rgba(42, 45, 76, 0.18);
  }}
  .hero h1 {{
    color: #fff !important;
    font-size: 1.55rem !important;
    font-weight: 700 !important;
    margin: 0 0 0.35rem !important;
    line-height: 1.2 !important;
  }}
  .hero p {{
    color: {PAL.periwinkle};
    margin: 0;
    font-size: 0.95rem;
    line-height: 1.45;
  }}

  .stat-pill {{
    display: inline-block;
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.18);
    border-radius: 999px;
    padding: 0.2rem 0.65rem;
    font-size: 0.78rem;
    margin-right: 0.35rem;
    margin-top: 0.55rem;
    color: {PAL.almond_silk};
  }}

  .subtle {{ color: var(--ov-muted); font-size: 0.9rem; }}
  .section-label {{
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: {PAL.dusty_grape};
    margin-bottom: 0.35rem;
  }}

  div[data-testid="stForm"] {{
    border: 1px solid #e8e4df;
    border-radius: 14px;
    padding: 0.85rem 1rem 0.65rem;
    background: #fff;
    box-shadow: 0 2px 12px rgba(42,45,76,0.04);
  }}

  div[data-testid="stForm"] div[data-testid="stTextInput"] input {{
    min-height: 44px;
    border-radius: 10px;
  }}

  div[data-testid="stForm"] div[data-testid="stFormSubmitButton"] > button {{
    min-height: 44px;
    margin-top: 0;
    white-space: nowrap;
  }}

  .stButton > button {{
    min-height: 44px;
    border-radius: 10px;
    border: 1px solid #e5e7eb;
    background: #fff;
    color: {PAL.space_indigo};
    font-weight: 500;
  }}
  .stButton > button[kind="primary"],
  div[data-testid="stFormSubmitButton"] > button {{
    background: linear-gradient(135deg, {PAL.vibrant_coral}, {PAL.tangerine_dream}) !important;
    color: #fff !important;
    border: none !important;
    font-weight: 600 !important;
  }}

  .query-banner {{
    background: linear-gradient(90deg, rgba(196,209,254,0.35), rgba(255,189,131,0.25));
    border: 1px solid {PAL.periwinkle};
    border-radius: 12px;
    padding: 0.75rem 1rem;
    margin: 0.65rem 0 0.85rem;
  }}
  .query-banner .query-text {{
    font-weight: 600;
    color: {PAL.space_indigo};
    font-size: 0.98rem;
    margin-bottom: 0.2rem;
  }}
  .query-banner .query-context {{
    color: {PAL.dusty_grape};
    font-size: 0.84rem;
  }}

  .result-row {{
    border: 1px solid #ece8e3;
    border-radius: 12px;
    padding: 0.65rem 0.75rem;
    margin-bottom: 0.45rem;
    background: #fff;
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
  }}
  .result-row:hover {{
    border-color: {PAL.periwinkle};
    box-shadow: 0 2px 10px rgba(42,45,76,0.06);
  }}
  .result-row.is-playing {{
    border-color: {PAL.vibrant_coral};
    box-shadow: 0 0 0 1px rgba(255,102,88,0.25);
  }}
  .result-title {{
    font-weight: 600;
    font-size: 0.92rem;
    color: {PAL.ink};
    line-height: 1.3;
    margin-bottom: 0.1rem;
  }}
  .result-meta {{
    color: var(--ov-muted);
    font-size: 0.8rem;
    margin-bottom: 0.35rem;
  }}
  .match-row {{
    display: flex;
    align-items: center;
    gap: 0.5rem;
  }}
  .match-track {{
    flex: 1;
    height: 8px;
    background: #ece8e3;
    border-radius: 999px;
    overflow: hidden;
  }}
  .match-fill {{
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, {PAL.vibrant_coral}, {PAL.tangerine_dream});
  }}
  .match-score {{
    font-size: 0.78rem;
    font-weight: 700;
    color: {PAL.space_indigo};
    min-width: 3.1rem;
    text-align: right;
  }}
  .score-pill {{
    display: inline-block;
    background: {PAL.periwinkle};
    color: {PAL.space_indigo};
    border-radius: 999px;
    padding: 0.12rem 0.5rem;
    font-size: 0.76rem;
    font-weight: 600;
  }}

  .va-legend {{
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem 0.85rem;
    margin: 0.35rem 0 0.75rem;
    font-size: 0.82rem;
    color: {PAL.dusty_grape};
  }}
  .va-legend span::before {{
    content: "";
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    margin-right: 0.35rem;
    vertical-align: -1px;
  }}
  .lg-happy::before {{ background: {PAL.quad_happy}; }}
  .lg-angry::before {{ background: {PAL.quad_angry}; }}
  .lg-sad::before {{ background: {PAL.quad_sad}; }}
  .lg-relaxed::before {{ background: {PAL.quad_relaxed}; }}
  .lg-query::before {{ background: {PAL.vibrant_coral}; border: 2px solid {PAL.space_indigo}; }}

  .footer-note {{
    margin-top: 1.25rem;
    padding-top: 0.85rem;
    border-top: 1px solid #ece8e3;
    color: var(--ov-muted);
    font-size: 0.82rem;
    line-height: 1.45;
  }}

  @media (max-width: 768px) {{
    .block-container {{ padding-left: 0.75rem; padding-right: 0.75rem; }}
    .hero h1 {{ font-size: 1.28rem !important; }}
  }}
</style>
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
"""
