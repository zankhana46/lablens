"""Download real-world OCSR benchmark tables (patent / literature drawings).

EVALUATION ONLY. These images were drawn by third parties and their licence is
"see original sources". We never train on them and never commit the images; the
repo holds only this script, ids, hashes and our own model predictions.

Source: Hugging Face dataset Keylab/OCSR-Benchmarks (a repackaging of public
benchmarks), pinned to one commit so the files cannot change underneath us.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

REPO = "Keylab/OCSR-Benchmarks"
REVISION = "2fdcdc59067acb36d84ddc82c1ace24c91d5ad71"  # dataset commit, not "main"
SUBSETS = ["USPTO", "CLEF", "JPO"]
OUT_DIR = Path("data/raw/ocsr_real")

ORIGINAL_SOURCES = {
    "USPTO": "US Patent Office drawings via the OSRA project (Rajan et al. 2020; Xiong et al. 2023)",
    "CLEF": "CLEF-IP 2012 test set (Rajan et al. 2020; Xiong et al. 2023)",
    "JPO": "Japanese Patent Office subset via OSRA / ChemInfty (Rajan et al. 2020; Xiong et al. 2023)",
}


def url_for(subset: str) -> str:
    return f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{subset}/test-00000-of-00001.parquet"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = {}
    for subset in SUBSETS:
        path = OUT_DIR / f"{subset}.parquet"
        if not path.exists():
            print(f"downloading {subset} ...")
            urllib.request.urlretrieve(url_for(subset), path)
        files[subset] = {
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
            "original_source": ORIGINAL_SOURCES[subset],
        }
    manifest = {
        "repo": REPO,
        "revision": REVISION,
        "license": "mixed - see original sources (no licence of its own)",
        "use": "evaluation only; images are not redistributed",
        "files": files,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(files, indent=2))


if __name__ == "__main__":
    main()
