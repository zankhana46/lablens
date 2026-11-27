"""Download a spread-out candidate pool of small molecules from the ChEMBL REST API.

Why the API and not the 279 MB FTP file: the FTP server was too slow (see docs).
Why strided pages: taking the first N molecules by ID would sample mostly old,
similar compounds. Instead we take PAGE_SIZE molecules at evenly spaced offsets
across the whole ID-ordered list, so the pool covers all of ChEMBL.

Restartable: every page is cached to disk, and cached pages are never re-fetched.
Reproducible: we record the ChEMBL release and a SHA-256 of every page in a manifest.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://www.ebi.ac.uk/chembl/api/data"
PAGE_SIZE = 1000
N_PAGES = 100  # 100 pages x 1000 = ~100K candidates, before our own filtering
MAX_RETRIES = 5
OUT_DIR = Path("data/raw/chembl_pages")
MANIFEST = Path("data/raw/chembl_manifest.json")

# Server-side filters. Cheap pre-filter only; the real drug-likeness filter
# (which we control and test) runs locally on the cached data.
FILTERS = {
    "molecule_type": "Small molecule",
    "molecule_properties__mw_freebase__gte": 150,
    "molecule_properties__mw_freebase__lte": 600,
    "order_by": "molecule_chembl_id",  # stable order => offsets are meaningful
}


def get_json(url: str) -> dict:
    """GET a URL and parse JSON, retrying with exponential backoff."""
    for attempt in range(MAX_RETRIES):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                return json.load(resp)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            wait = 2**attempt
            print(f"  retry {attempt + 1}/{MAX_RETRIES} in {wait}s ({exc})")
            time.sleep(wait)
    raise RuntimeError(f"giving up on {url}")


def molecule_url(limit: int, offset: int) -> str:
    query = urllib.parse.urlencode({**FILTERS, "limit": limit, "offset": offset})
    return f"{API}/molecule.json?{query}"


def slim(record: dict) -> dict | None:
    """Keep only the fields we use. Returns None if the record has no SMILES."""
    structures = record.get("molecule_structures") or {}
    smiles = structures.get("canonical_smiles")
    if not smiles:
        return None
    props = record.get("molecule_properties") or {}
    return {
        "chembl_id": record["molecule_chembl_id"],
        "smiles": smiles,
        "mw": props.get("mw_freebase"),
    }


def fetch_page(offset: int) -> Path:
    """Fetch one page (or reuse the cached copy) and return its path."""
    path = OUT_DIR / f"page_{offset:08d}.json"
    if path.exists():
        return path
    data = get_json(molecule_url(PAGE_SIZE, offset))
    rows = [r for r in map(slim, data["molecules"]) if r is not None]
    path.write_text(json.dumps(rows, separators=(",", ":")))
    return path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    release = get_json(f"{API}/status.json")["chembl_db_version"]
    total = get_json(molecule_url(1, 0))["page_meta"]["total_count"]
    stride = total // N_PAGES
    offsets = [i * stride for i in range(N_PAGES)]
    print(f"{release}: {total} matching molecules, stride {stride}")

    pages = {}
    for i, offset in enumerate(offsets, 1):
        path = fetch_page(offset)
        pages[path.name] = sha256(path)
        print(f"[{i}/{N_PAGES}] offset {offset} -> {path.name}")

    MANIFEST.write_text(
        json.dumps(
            {
                "source": "ChEMBL REST API",
                "release": release,
                "license": "CC BY-SA 3.0",
                "filters": FILTERS,
                "total_matching": total,
                "page_size": PAGE_SIZE,
                "stride": stride,
                "page_sha256": pages,
            },
            indent=2,
        )
    )
    print(f"done. manifest: {MANIFEST}")


if __name__ == "__main__":
    main()
