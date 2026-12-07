"""CLI entrypoint forwarding to `eqpred.eval.ai_lab.export_colab_bundle`."""

from __future__ import annotations

import argparse
from pathlib import Path

from eqpred.eval.ai_lab import export_colab_bundle


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Google Colab Pro GPU AI Lab bundle")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    out = export_colab_bundle(out_dir=args.out_dir)
    print(f"exported Colab AI Lab bundle to {out['bundle_dir']}")
    for row in out["files"]:
        print(f"  {row['name']:30s} ({row['mb']:.2f} MB)")


if __name__ == "__main__":
    main()
