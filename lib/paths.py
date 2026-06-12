from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml


def app_root() -> Path:
    return Path(__file__).resolve().parents[1]


def load_config() -> dict:
    cfg_path = app_root() / "config.yaml"
    with cfg_path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _models_root(root: Path, cfg: dict) -> Path:
    if env_root := os.environ.get("OVMMER_MODELS_ROOT"):
        return Path(env_root).expanduser().resolve()
    configured = Path(cfg["models"]["root"])
    if configured.is_absolute():
        return configured
    return (root / configured).resolve()


@dataclass(frozen=True)
class AppPaths:
    root: Path
    models_root: Path
    catalog_csv: Path
    clips_dir: Path
    index_npz: Path
    query_bank: Path
    channels_file: Path
    distributor_channels_file: Path
    bootstrap_catalog: Path
    student_checkpoint: Path
    clap_checkpoint: Path


def get_paths() -> AppPaths:
    root = app_root()
    cfg = load_config()
    demo = cfg["demo"]
    models_cfg = cfg["models"]
    models_root = _models_root(root, cfg)
    return AppPaths(
        root=root,
        models_root=models_root,
        catalog_csv=root / demo["catalog_csv"],
        clips_dir=root / demo["clips_dir"],
        index_npz=root / demo["index_npz"],
        query_bank=root / demo["query_bank"],
        channels_file=root / demo["seeds"]["channels"],
        distributor_channels_file=root / demo["seeds"]["distributors"],
        bootstrap_catalog=root / demo["seeds"]["bootstrap"],
        student_checkpoint=models_root / models_cfg["student_checkpoint"],
        clap_checkpoint=models_root / models_cfg["clap_checkpoint"],
    )
