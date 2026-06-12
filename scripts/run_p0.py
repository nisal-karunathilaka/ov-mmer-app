#!/usr/bin/env python3
"""Run a small end-to-end pipeline: scrape → download → index."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.runtime import venv_python


def run_step(script: str, extra: list[str] | None = None) -> None:
    py = venv_python()
    cmd = [str(py), str(SCRIPTS / script)] + (extra or [])
    print(f"\n>>> {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Scrape catalog, download clips, and build index.")
    ap.add_argument("--limit", type=int, default=200, help="Catalog / clip / index limit.")
    ap.add_argument("--bootstrap-only", action="store_true", help="Use bootstrap CSV only (skip channel scrape).")
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--skip-index", action="store_true")
    args = ap.parse_args()

    extra = ["--limit", str(args.limit)]
    if args.bootstrap_only:
        run_step("scrape_catalog.py", ["--bootstrap-only", *extra])
    else:
        run_step("scrape_catalog.py", extra)

    if not args.skip_download:
        run_step("download_clips.py", extra)

    if not args.skip_index:
        run_step("build_index.py", extra)

    print("\nPipeline complete. Start the app with:\n  ./run app")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
