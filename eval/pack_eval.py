"""Zip the test sets (JSONL + manifest + only the images they reference) for upload to Kaggle.

    uv run python eval/pack_eval.py            # -> build/eval_pack.zip

Unzip so that the `data/` folder sits next to the repo's `eval/` folder (or pass --data-root to infer.py).
The real-world OCSR images are third-party: keep the Kaggle dataset PRIVATE (see data/README.md).
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

DATA_ROOT = Path("data")
DEFAULT_DATASETS = [
    "datasets/dose_response/test.jsonl",
    "datasets/ocsr/test.jsonl",
    "datasets/ocsr_real/test.jsonl",
    "datasets/free_text/test.jsonl",
]
DEFAULT_OUT = Path("build/eval_pack.zip")


def files_for(dataset: Path, data_root: Path) -> list[Path]:
    """The dataset file, its manifest, and every image it references (all relative to data_root)."""
    records = [json.loads(line) for line in dataset.read_text().splitlines() if line.strip()]
    images = sorted({r["image_path"] for r in records})
    missing = [i for i in images if not (data_root / i).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing for {dataset}, e.g. {missing[:3]}")
    out = [dataset.relative_to(data_root), (dataset.parent / "manifest.json").relative_to(data_root)]
    return out + [Path(i) for i in images]


def pack(datasets: list[str], data_root: Path, out: Path) -> tuple[int, int]:
    """Write the zip; return (number of files, total bytes before compression)."""
    names: list[Path] = []
    for d in datasets:
        names += files_for(data_root / d, data_root)
    unique = sorted(set(names))
    out.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in unique:
            z.write(data_root / name, (Path("data") / name).as_posix())
            total += (data_root / name).stat().st_size
    return len(unique), total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS, help="paths relative to the data root")
    args = parser.parse_args()
    n, total = pack(args.datasets, args.data_root, args.out)
    print(f"{args.out}: {n} files, {total / 1e6:.1f} MB raw, {args.out.stat().st_size / 1e6:.1f} MB zipped")


if __name__ == "__main__":
    main()
