# Model checkpoints

Place trained weights in this directory before running `./run index` or `./run app`.

| File | Role | Size (approx.) |
|------|------|----------------|
| `student_model_15sec.pth` | Fusion student (15 s variant) from OV-MMER training | ~7 MB |
| `music_audioset_epoch_15_esc_90.14.pt` | LAION-CLAP HTSAT-base audio encoder | ~2.2 GB |

**SBERT** (`all-MiniLM-L6-v2`) is downloaded automatically on first query via `sentence-transformers`.

## Obtain checkpoints

Copy from the main [OV-MMER](https://github.com/nisal-karunathilaka/ov-mmer) research repository after training, or from your local `models/` output:

```bash
cp /path/to/ov-mmer/models/student_model_15sec.pth models/
cp /path/to/ov-mmer/models/music_audioset_epoch_15_esc_90.14.pt models/
```

Override the models directory:

```bash
export OVMMER_MODELS_ROOT=/custom/path/to/models
```

These files are **gitignored** due to size. Use Git LFS or release assets if publishing checkpoints separately.
