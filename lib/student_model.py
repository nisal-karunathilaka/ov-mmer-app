"""Student fusion network (inference-only copy for OV-MMER-APP)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 1e-5
    epochs: int = 100
    early_stopping_patience: int = 15
    dropout: float = 0.3
    p_drop_audio: float = 0.15
    p_drop_lyrics: float = 0.15
    hidden_dim: int = 512
    audio_dim: int = 512
    text_dim: int = 384
    output_dim: int = 384
    seed: int = 42


class StudentFusionNetwork(nn.Module):
    def __init__(self, cfg: TrainConfig):
        super().__init__()
        self.cfg = cfg
        self.audio_net = nn.Sequential(
            nn.Linear(cfg.audio_dim, cfg.hidden_dim),
            nn.BatchNorm1d(cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
        )
        self.text_net = nn.Sequential(
            nn.Linear(cfg.text_dim, cfg.hidden_dim),
            nn.BatchNorm1d(cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
        )
        self.attention = nn.Sequential(
            nn.Linear(cfg.hidden_dim * 2, 128),
            nn.ReLU(),
            nn.Linear(128, 2),
            nn.Softmax(dim=1),
        )
        self.fusion_net = nn.Sequential(
            nn.Linear(cfg.hidden_dim * 2, cfg.hidden_dim),
            nn.BatchNorm1d(cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.output_dim),
        )

    def forward(self, audio: torch.Tensor, lyrics: torch.Tensor) -> torch.Tensor:
        a = self.audio_net(audio)
        t = self.text_net(lyrics)
        cat = torch.cat([a, t], dim=1)
        w = self.attention(cat)
        fused = torch.cat([a * w[:, 0:1], t * w[:, 1:2]], dim=1)
        out = self.fusion_net(fused)
        return torch.nn.functional.normalize(out, p=2, dim=1)
