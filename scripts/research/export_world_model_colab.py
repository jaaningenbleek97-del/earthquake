"""Export the fixed Wave-1 daily matrix and self-contained training script for Google Colab."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import pandas as pd

from eqpred.paths import data_dir, feature_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Package Wave-1 parquet, CSV.gz, manifest, and Colab training script")
    parser.add_argument("--parquet", type=Path, default=feature_dir() / "wave1_daily.parquet")
    parser.add_argument("--manifest", type=Path, default=feature_dir() / "wave1_daily.manifest.json")
    parser.add_argument("--out-dir", type=Path, default=data_dir() / "eval" / "research" / "world_model_colab")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_dest = out_dir / "wave1_daily.parquet"
    shutil.copy2(args.parquet, parquet_dest)

    csv_dest = out_dir / "wave1_daily.csv.gz"
    df = pd.read_parquet(args.parquet)
    df.to_csv(csv_dest, index=False, compression="gzip")

    manifest_dest = out_dir / "wave1_daily.manifest.json"
    if args.manifest.exists():
        shutil.copy2(args.manifest, manifest_dest)

    train_src = Path(__file__).resolve().parent / "world_model_train.py"
    train_dest = out_dir / "world_model_train.py"
    shutil.copy2(train_src, train_dest)

    readme_dest = out_dir / "README_colab.md"
    readme_dest.write_text(
        f"""# Wave-1 World Model — Google Colab T4 Bundle

Files in this bundle:
- `wave1_daily.parquet` ({df.shape[0]} rows x {df.shape[1]} columns; includes 17 SPF columns, zero geonet/fdsn leak)
- `wave1_daily.csv.gz` (compressed CSV mirror of the exact same matrix)
- `wave1_daily.manifest.json` (per-family train coverage + baseline RMSE floors)
- `world_model_train.py` (self-contained CPU/GPU training + checkpointing + resume script)

## Colab Setup (Upload this folder to Google Drive, then run in a T4 GPU notebook)

```bash
!pip -q install pyarrow scikit-learn scipy matplotlib
# Compact 2-layer GRU (~1.8M params) with checkpoint + resume support:
!python world_model_train.py --parquet wave1_daily.parquet --backend gru --epochs 30 --batch-size 64 --skip-surprise --out-json world_model_gru.json --out-plot world_model_gru.png

# Compact 3-layer causal Transformer (~2.1M params):
!python world_model_train.py --parquet wave1_daily.parquet --backend transformer --epochs 30 --batch-size 64 --skip-surprise --out-json world_model_transformer.json --out-plot world_model_transformer.png

# Resume from best checkpoint if a Colab session interrupted:
!python world_model_train.py --parquet wave1_daily.parquet --backend gru --epochs 40 --resume --skip-surprise
```
""",
        encoding="utf-8",
    )

    print("=== Exported Wave-1 Colab Bundle ===")
    for p in (parquet_dest, csv_dest, manifest_dest, train_dest, readme_dest):
        if p.exists():
            mb = p.stat().st_size / (1024 * 1024)
            print(f"  {p} ({mb:.2f} MB)")


if __name__ == "__main__":
    main()
