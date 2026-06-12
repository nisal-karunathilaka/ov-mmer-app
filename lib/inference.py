from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sentence_transformers import SentenceTransformer

from .audio_segments import segment_start_times
from .paths import get_paths, load_config
from .student_model import StudentFusionNetwork, TrainConfig


def load_student_model(device: torch.device | None = None) -> nn.Module:
    paths = get_paths()
    ckpt_path = paths.student_checkpoint
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Missing student checkpoint: {ckpt_path}\n"
            "Copy student_model_15sec.pth into the configured models root "
            f"({paths.models_root}) or set OVMMER_MODELS_ROOT."
        )

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    train_cfg = payload.get("train_cfg") or {}
    cfg = TrainConfig(**train_cfg)
    model = StudentFusionNetwork(cfg)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device)


def load_clap_model(device: str | None = None):
    from laion_clap import CLAP_Module

    paths = get_paths()
    ckpt = paths.clap_checkpoint
    if not ckpt.exists():
        raise FileNotFoundError(
            f"Missing CLAP checkpoint: {ckpt}\n"
            f"Place music_audioset_epoch_15_esc_90.14.pt under {paths.models_root}."
        )

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = CLAP_Module(enable_fusion=False, amodel="HTSAT-base", device=device)
    model.load_ckpt(ckpt=str(ckpt))
    return model, device


def load_query_encoder(device: str | None = None) -> SentenceTransformer:
    cfg = load_config()
    model_name = cfg["models"]["sbert_model"]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return SentenceTransformer(model_name, device=device)


def _prepare_audio_chunk(chunk: np.ndarray) -> np.ndarray:
    audio = chunk.astype(np.float32)
    peak = float(np.abs(audio).max())
    if peak > 1.0:
        audio = audio / peak
    return audio


def _clap_embed_audio(clap_model, audio: np.ndarray) -> np.ndarray:
    emb = clap_model.get_audio_embedding_from_data(x=[audio], use_tensor=False)
    vec = np.array(emb[0], dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec = vec / norm
    return vec


@torch.no_grad()
def clap_embed_file(clap_model, audio_path: Path, sample_rate: int = 48000) -> np.ndarray:
    import librosa

    audio, _ = librosa.load(audio_path, sr=sample_rate, mono=True)
    if audio.size == 0:
        raise ValueError(f"Empty audio file: {audio_path}")
    audio = _prepare_audio_chunk(audio)
    max_samples = 30 * sample_rate
    if len(audio) > max_samples:
        audio = audio[:max_samples]
    return _clap_embed_audio(clap_model, audio)


@torch.no_grad()
def clap_embed_multi_segment(
    clap_model,
    audio_path: Path,
    duration_sec: float | int | None,
    sample_rate: int = 48000,
    clip_dur: float = 15.0,
    positions: list[float] | None = None,
    audio_offset_sec: float = 0.0,
) -> np.ndarray:
    """Mean-pool L2-normalized CLAP vectors from proportional song segments."""
    import librosa

    positions = positions or [0.2, 0.5, 0.75]
    audio, _ = librosa.load(audio_path, sr=sample_rate, mono=True)
    if audio.size == 0:
        raise ValueError(f"Empty audio file: {audio_path}")

    file_dur = len(audio) / sample_rate
    track_dur = float(duration_sec or (file_dur + audio_offset_sec))
    track_dur = max(track_dur, file_dur + audio_offset_sec, clip_dur + 1.0)

    min_samples = int(max(1.0, clip_dur * 0.5) * sample_rate)
    vecs: list[np.ndarray] = []
    for start_sec in segment_start_times(track_dur, positions, clip_dur):
        rel_start = max(0.0, start_sec - audio_offset_sec)
        start = int(rel_start * sample_rate)
        end = start + int(clip_dur * sample_rate)
        chunk = audio[start:end]
        if chunk.size < min_samples:
            continue
        vecs.append(_clap_embed_audio(clap_model, _prepare_audio_chunk(chunk)))

    if not vecs:
        return clap_embed_file(clap_model, audio_path, sample_rate=sample_rate)

    agg = np.mean(np.stack(vecs, axis=0), axis=0).astype(np.float32)
    norm = float(np.linalg.norm(agg))
    if norm > 1e-8:
        agg = agg / norm
    return agg


@torch.no_grad()
def student_audio_only(model: nn.Module, clap_vec: np.ndarray, device: torch.device) -> np.ndarray:
    """Audio-only demo embedding: audio branch + fusion, lyrics path zeroed.

    Using model(a, 0) collapses cross-domain CLAP inputs because text_net(0) is
    near-constant (bias terms). Skipping attention and silencing the lyric side
    of fusion preserves more acoustic diversity for zero-shot Sinhala retrieval.
    """
    a_in = torch.tensor(clap_vec, dtype=torch.float32, device=device).unsqueeze(0)
    a = model.audio_net(a_in)
    fused = torch.cat([a, torch.zeros_like(a)], dim=1)
    out = model.fusion_net(fused)
    out = torch.nn.functional.normalize(out, p=2, dim=1)
    return out.squeeze(0).detach().cpu().numpy().astype(np.float32)


def encode_query(encoder: SentenceTransformer, text: str) -> np.ndarray:
    vec = encoder.encode([text], convert_to_numpy=True, normalize_embeddings=True)[0]
    return vec.astype(np.float32)
