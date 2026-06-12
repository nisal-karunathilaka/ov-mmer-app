# OV-MMER-APP

Interactive **open-vocabulary mood playlist** demo for **Sinhala music**, built on the fusion student from the OV-MMER research codebase.

**Publication:** *Enhancing Music Recommendation Systems with Open-Vocabulary Multimodal Emotion Retrieval: A Cross-Dataset Semantic Fusion Approach*  
**Author:** Ranpati Dewage Nisal Chamara Karunathilaka (MSc Data Science & AI, University of Sri Jayewardenepura, 2026)

This repository is the **deployable application** companion to the main research implementation ([`ov-mmer`](https://github.com/nisal-karunathilaka/ov-mmer)). It applies the trained **15-second audio-only student** to a curated YouTube catalog and exposes **cosine retrieval** in a Streamlit UI — no training code, no raw research datasets.

---

## What this demo does

| Stage | Method |
|-------|--------|
| **Catalog** | Official Sri Lankan artist + distributor YouTube channels (metadata via yt-dlp) |
| **Audio** | 15 s tri-segment excerpts (20 % / 50 % / 75 % of track) → LAION-CLAP (512-d) |
| **Index** | Student fusion network → **384-d** vectors aligned with SBERT emotion space |
| **Query** | Free-text English mood phrase → **SBERT** (`all-MiniLM-L6-v2`) |
| **Retrieval** | Cosine similarity over precomputed index → ranked playlist + YouTube player |

At inference the demo uses the **audio-only student path** (lyrics branch zeroed): CLAP audio features are projected into the same semantic space used for open-vocabulary emotion tags during training.

---

## Deploy on Streamlit Community Cloud (recommended)

The public GitHub repo is **lean** (~few MB of code). Heavy artefacts are **not committed**:

| Artefact | Size | How Cloud gets it |
|----------|------|-------------------|
| `index.npz` | ~15 MB | **Streamlit Secret** URL (GitHub Release / HF) |
| CLAP + student weights | ~2.2 GB | Not needed at runtime (index is prebuilt) |
| Audio clips | ~27 GB | Not needed (YouTube playback only) |

### Steps

1. **Upload `demo/data/index.npz`** to a [GitHub Release](https://docs.github.com/en/repositories/releasing-projects-on-github) (or Hugging Face / cloud storage). Copy the direct download URL.

2. **Push this repo** to GitHub (only code + `demo/query_bank.txt` + seeds).

3. **Streamlit Cloud** → [share.streamlit.io](https://share.streamlit.io) → New app → select repo, main file: `app.py`.

4. **Settings → Secrets** (see [`.streamlit/secrets.toml.example`](.streamlit/secrets.toml.example)):

```toml
ovmmer_index_url = "https://github.com/YOUR_USER/ov-mmer-app/releases/download/v1.0.0/index.npz"
```

5. Deploy. On first load the app downloads the index once into `demo/data/`.

`requirements.txt` is the **slim runtime** set (Streamlit, SBERT, Plotly). No yt-dlp / CLAP on Cloud.

---

## Local development (full pipeline)

**Requirements:** Python 3.11+, **ffmpeg**, ~3 GB for CLAP checkpoint.

```bash
git clone https://github.com/nisal-karunathilaka/ov-mmer-app.git
cd ov-mmer-app

python -m venv .venv && source .venv/bin/activate
pip install -r requirements-build.txt
```

Place checkpoints in `models/` (see [`models/README.md`](models/README.md)), then build the 10k catalog locally:

```bash
./run catalog-10k --target 10000 --sync-catalog
./run download --workers 4
./run index --skip-indexed
./run app
```

Or smoke test: `./run pipeline --limit 200`

---

## Commands

| Command | Description |
|---------|-------------|
| `./run setup` | Create `.venv` and install dependencies |
| `./run app` | Start Streamlit demo |
| `./run catalog-10k --sync-catalog` | Re-scrape channels and cap catalog at 10 000 tracks |
| `./run download [--workers N]` | Download missing audio clips (parallel, rate-limit aware) |
| `./run index [--skip-indexed]` | Build or extend `demo/data/index.npz` |
| `./run pipeline --limit N` | Scrape → download → index (small end-to-end test) |
| `./run scrape --limit N` | Metadata-only channel scrape |
| `./run enrich-years` | Optional release-year enrichment (metadata only) |

---

## Repository layout

```
OV-MMER-APP/
├── app.py                 # Streamlit UI
├── config.yaml            # Paths, pipeline, model names
├── run                    # CLI entrypoint
├── lib/
│   ├── inference.py       # CLAP, SBERT, student audio-only embed
│   ├── search.py          # Cosine retrieval
│   ├── scrape_catalog.py  # (via scripts/) channel scrape + quality filters
│   └── …
├── scripts/
│   ├── build_catalog_10k.py
│   ├── build_index.py
│   ├── download_clips.py
│   └── scrape_catalog.py
├── demo/
│   ├── data/
│   │   ├── catalog.csv    # Curated track metadata (shipped)
│   │   ├── clips/         # Local audio excerpts (gitignored)
│   │   └── index.npz      # Embedding index (gitignored; build locally)
│   ├── query_bank.txt     # Example open-vocabulary queries
│   └── seeds/
│       ├── official_channels.txt
│       └── distributor_channels.txt
└── models/                # Checkpoints (gitignored; see models/README.md)
```

---

## Catalog and quality filters

Tracks are discovered from **distributor channels first**, then **artist official channels**, sorted by popularity. Filters remove covers, karaoke, live sessions, compilations, medleys, and non-studio uploads where possible. Duration is limited to **90–600 s** individual songs.

The default catalog targets **10 000 unique tracks** (one YouTube ID per song; tri-segment pooling uses a single excerpt file per track).

---

## Relationship to the research codebase

| | Research repo (`ov-mmer`) | This app (`ov-mmer-app`) |
|--|---------------------------|---------------------------|
| **Purpose** | Train fusion student, reproduce thesis experiments | Deploy retrieval on Sinhala YouTube catalog |
| **Data** | GlobalMood + TROMPA-MER harmonised corpus | YouTube official-channel metadata |
| **Training** | `train` CLI, cosine loss to SBERT descriptions | Uses frozen `student_model_15sec.pth` |
| **Evaluation** | Objectives 1–3, VA plots, ablations | Interactive mood search + query bank |
| **Baseline** | In-repo experiments | Companion **OV-MMER-CLAP** repo for CLAP-only zero-shot comparison |

---

## Configuration

Edit `config.yaml` for clip length, segment positions, download workers, and channel lists. Override model location:

```bash
export OVMMER_MODELS_ROOT=/path/to/models
```

---

## Gitignored artefacts (local / Release only)

| Path | Size | In git? |
|------|------|---------|
| `models/*.pt`, `*.pth` | ~2.2 GB | No |
| `demo/data/clips/` | ~27 GB | No |
| `demo/data/index.npz` | ~15 MB | No — use Release + Secret on Cloud |
| `demo/data/catalog.csv` | ~2.6 MB | No — rebuild with `./run catalog-10k` |

Clips are **retained after indexing** (`delete_clips_after_index: false`) for local re-indexing.

---

## Honest limits

- Catalog quality depends on YouTube metadata and channel curation; not all covers or re-uploads are eliminated.
- Cross-domain transfer: student trained on GlobalMood/TROMPA-MER, deployed on Sinhala YouTube.
- Queries are **English open-vocabulary**; SBERT encodes text, not Sinhala script.
- YouTube videos may go offline; re-run `./run download` and `./run index --skip-indexed` to refresh.
- No YouTube API key required; playback uses the IFrame Player API.

---

## Citation

If you use this demo or the underlying method, please cite:

```bibtex
@mastersthesis{karunathilaka2026ovmmer,
  author  = {Karunathilaka, Ranpati Dewage Nisal Chamara},
  title   = {Enhancing Music Recommendation Systems with Open-Vocabulary Multimodal Emotion Retrieval: A Cross-Dataset Semantic Fusion Approach},
  school  = {University of Sri Jayewardenepura},
  year    = {2026},
  type    = {MSc thesis}
}
```

---

## Licence and data use

Application code is provided for **academic research and demonstration**. The bundled `catalog.csv` lists publicly available YouTube metadata only; **audio is not redistributed** in this repository. Downloaded clips are stored locally under `demo/data/clips/` for indexing. Respect YouTube's terms of service and artist rights when using the demo.

For the full training pipeline, datasets, and reproduced experiments, see the main [OV-MMER](https://github.com/nisal-karunathilaka/ov-mmer) repository.
