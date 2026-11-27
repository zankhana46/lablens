"""The logic behind the five LabLens MCP tools. No MCP library in here: every function takes an `ask` callable
(model name, image path, question) -> Reply, so tests can script the model and nothing needs a GPU.

Rules these tools follow:
  * the prompts are exactly the ones used in training and evaluation (a test compares them with the data generators);
  * a model answer is checked before it is returned (RDKit for SMILES, the strict answer schemas for Task B) and a
    failed check is reported as such, never repaired or hidden;
  * numbers about accuracy are never written here: `model_info` reads them from results/.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
for _folder in ("eval", "serve"):  # flat layout on Kaggle; repo layout everywhere else
    sys.path.insert(0, str(_ROOT / _folder))

from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors  # noqa: E402

import guardrails  # noqa: E402
from client import BASE_MODEL, Reply  # noqa: E402
from infer import MODEL_ID, MODEL_REVISION  # noqa: E402
from parsing import parse_answer, parse_smiles  # noqa: E402

RDLogger.DisableLog("rdApp.*")

Ask = Callable[[str, Path, str], Reply]

MAX_IMAGE_BYTES = 10 * 1024 * 1024
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
MAX_QUESTION_CHARS = 1000
COMPOUND_NAME = re.compile(
    r"^[\w .\-()/+]{1,60}$"
)  # labels like "Compound A" or "CHEM-3384", nothing that could steer the prompt
MORGAN_RADIUS, MORGAN_BITS = 2, 2048  # the same fingerprint the scorer uses for Tanimoto
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)

# Copies of the training prompts (tests/test_mcp_tools.py fails if they ever differ from the data generators').
OCSR_QUESTION = (
    "Task: image_to_smiles. Read the chemical structure in the image and answer with its SMILES string only."
)
_PREFIX = "Task: dose_response_qa. "
DOSE_RESPONSE_TEMPLATES = {
    "ic50": _PREFIX
    + "What is the IC50 of {name}? Answer with JSON only, like "
    + '{{"status":"ok","compound":"{name}","ic50":<number>,"unit":"<nM, uM or M>"}}. '
    + 'If the IC50 cannot be determined from the plot, use "status":"cannot_determine" with null for ic50 and unit.',
    "max_inhibition": _PREFIX
    + "What is the maximum inhibition (%) of {name} at the highest tested concentration? "
    + 'Answer with JSON only, like {{"status":"ok","compound":"{name}","max_inhibition":<number>}}.',
    "complete": _PREFIX
    + "Is the dose-response curve of {name} complete, with both the bottom and top plateaus reached? "
    + 'Answer with JSON only, like {{"status":"ok","compound":"{name}","complete":<true or false>}}.',
    "most_potent": _PREFIX
    + "Which compound is the most potent (lowest IC50)? "
    + 'Answer with JSON only, like {{"status":"ok","most_potent":"<compound name>"}}.',
}

SMILES_CAVEAT = (
    "The model often returns a structure that is valid but not the exact molecule. Check it against a trusted "
    "source before relying on it; model_info lists the measured accuracy."
)
DOSE_RESPONSE_CAVEAT = (
    "IC50 values are the least reliable answer and are best read as estimates; model_info lists the measured "
    "accuracy. Answers were only evaluated on synthetic plots."
)
FIGURE_NOTE = "This model was only evaluated on dose-response plots; answers about other figures are untested."


class ToolError(ValueError):
    """A problem with the request itself, worded for the person (or agent) who made it."""


# ------------------------------------------------------------------ input checks


def check_image(image_path: str) -> Path:
    path = Path(image_path).expanduser()
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        raise ToolError(f"unsupported image type {path.suffix!r}; use one of {sorted(IMAGE_SUFFIXES)}")
    if not path.is_file():
        raise ToolError(f"no image file at {image_path!r}")
    if path.stat().st_size > MAX_IMAGE_BYTES:
        raise ToolError(f"image is larger than {MAX_IMAGE_BYTES // (1024 * 1024)} MB")
    return path


def check_compound(compound: str) -> str:
    name = compound.strip()
    if not COMPOUND_NAME.match(name):
        raise ToolError("compound must be a short label such as 'Compound A' (letters, digits, spaces, . - _ / + ( ))")
    return name


def check_question(question: str) -> str:
    text = question.strip()
    if not text:
        raise ToolError("question is empty")
    if len(text) > MAX_QUESTION_CHARS:
        raise ToolError(f"question is longer than {MAX_QUESTION_CHARS} characters")
    return text


# ------------------------------------------------------------------ chemistry helpers


def inspect_smiles(text: str) -> dict:
    """What RDKit says about a model answer. `smiles` is None when the answer was not a single SMILES string."""
    smiles = parse_smiles(text, lenient=False)
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return {
        "smiles": smiles,
        "valid": mol is not None,
        "canonical_smiles": Chem.MolToSmiles(mol) if mol is not None else None,
        "formula": rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None,
    }


def read_structure(ask: Ask, path: Path) -> dict:
    reply = ask("task_a", path, OCSR_QUESTION)
    result = inspect_smiles(reply.text)
    result["raw"] = reply.text
    result["truncated"] = reply.truncated
    return result


# ------------------------------------------------------------------ the tools


def image_to_smiles(ask: Ask, image_path: str) -> dict:
    result = read_structure(ask, check_image(image_path))
    if result["smiles"] is None:
        result["note"] = "the answer was not a single SMILES string"
    elif not result["valid"]:
        result["note"] = "the answer is not a valid SMILES string"
    return {**result, "flags": guardrails.smiles_flags(result), "model": "task_a", "caveat": SMILES_CAVEAT}


def _answer_block(reply: Reply, question_type: str, compound: str | None) -> dict:
    parsed = parse_answer(reply.text, question_type, lenient=False)
    block = {
        "valid": parsed.answer is not None,
        "answer": parsed.answer.model_dump() if parsed.answer is not None else None,
        "error": parsed.error,
        "raw": reply.text,
        "truncated": reply.truncated,
    }
    if compound is not None and parsed.answer is not None:
        block["answers_the_asked_compound"] = getattr(parsed.answer, "compound", None) == compound
    return block


def dose_response_questions(name: str) -> dict[str, str]:
    """The four training prompts for one compound. Every template goes through format(), which also turns the doubled
    braces (written for format) into the single braces the model was trained on, even when there is no name to fill."""
    return {kind: template.format(name=name) for kind, template in DOSE_RESPONSE_TEMPLATES.items()}


def analyze_dose_response(ask: Ask, image_path: str, compound: str) -> dict:
    path, name = check_image(image_path), check_compound(compound)
    questions = dose_response_questions(name)
    with ThreadPoolExecutor(len(questions)) as pool:
        replies = dict(zip(questions, pool.map(lambda q: ask("task_b", path, q), questions.values()), strict=True))
    blocks = {
        kind: _answer_block(reply, kind, None if kind == "most_potent" else name) for kind, reply in replies.items()
    }
    flags = guardrails.dose_response_flags(blocks)
    return {"compound": name, **blocks, "flags": flags, "model": "task_b", "caveat": DOSE_RESPONSE_CAVEAT}


def ask_figure(ask: Ask, image_path: str, question: str) -> dict:
    path, text = check_image(image_path), check_question(question)
    reply = ask("task_b", path, text)
    flags = guardrails.figure_flags(reply.text, reply.truncated)
    return {"answer": reply.text, "truncated": reply.truncated, "flags": flags, "model": "task_b", "note": FIGURE_NOTE}


def tanimoto(smiles_a: str, smiles_b: str) -> float:
    fingerprints = [_MORGAN.GetFingerprint(Chem.MolFromSmiles(s)) for s in (smiles_a, smiles_b)]
    return DataStructs.TanimotoSimilarity(*fingerprints)


def compare_molecules(ask: Ask, image_path_a: str, image_path_b: str) -> dict:
    paths = [check_image(image_path_a), check_image(image_path_b)]
    with ThreadPoolExecutor(2) as pool:
        first, second = pool.map(lambda p: read_structure(ask, p), paths)
    both_valid = first["valid"] and second["valid"]
    result = {
        "a": first,
        "b": second,
        "same_molecule": first["canonical_smiles"] == second["canonical_smiles"] if both_valid else None,
        "tanimoto": round(tanimoto(first["smiles"], second["smiles"]), 4) if both_valid else None,
        "flags": guardrails.compare_flags(first, second),
        "model": "task_a",
        "caveat": SMILES_CAVEAT,
    }
    if not both_valid:
        bad = [side for side, r in (("a", first), ("b", second)) if not r["valid"]]
        result["warning"] = f"no comparison: the model's answer for image {' and '.join(bad)} is not a valid structure"
    return result


# ------------------------------------------------------------------ model_info

_METRIC_RUNS = {
    "task_a": ("main_a_test", "synthetic test set"),
    "task_a_real": ("main_a_real", "real patent drawings"),
    "task_b": ("main_b_test", "synthetic dose-response test set"),
}
HUB_REPOS = {"task_a": "zankhana4602/lablens-task-a", "task_b": "zankhana4602/lablens-task-b"}


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _interval(block: dict) -> dict:
    return {k: block[k] for k in ("estimate", "low", "high", "n")}


def measured_metrics(results_dir: Path) -> dict:
    """Accuracy of the adapters, copied from results/<run>/metrics.json (strict scoring); missing runs are skipped."""
    out = {}
    for name, (run, description) in _METRIC_RUNS.items():
        metrics = _read_json(results_dir / run / "metrics.json")
        if metrics is None:
            continue
        overall = metrics["strict"]["overall"]
        keys = ("valid", "exact", "tanimoto") if name.startswith("task_a") else ("correct",)
        entry = {"run": run, "test_set": description, "items": metrics["n"]}
        entry.update({k: _interval(overall[k]) for k in keys})
        if name == "task_b":
            entry["correct_by_question_type"] = {
                t: _interval(v["correct"]) for t, v in metrics["strict"]["by_type"].items()
            }
        out[name] = entry
    return out


def adapter_hashes(results_dir: Path) -> dict:
    hashes = {}
    for name, run in (("task_a", "main_a_test"), ("task_b", "main_b_test")):
        meta = _read_json(results_dir / run / "run_meta.json")
        if meta and meta.get("adapter"):
            hashes[name] = meta["adapter"].get("sha256")
    return hashes


def model_info(results_dir: Path, server_up: Callable[[], bool]) -> dict:
    hashes = adapter_hashes(results_dir)
    metrics = measured_metrics(results_dir)
    return {
        "base_model": {"id": MODEL_ID, "revision": MODEL_REVISION, "served_as": BASE_MODEL},
        "adapters": {name: {"hub_repo": repo, "adapter_sha256": hashes.get(name)} for name, repo in HUB_REPOS.items()},
        "server_reachable": server_up(),
        "measured": metrics or None,
        "measured_note": (
            "strict scoring on held-out test sets with 95% intervals, copied from results/*/metrics.json"
            if metrics
            else "results/ was not found next to this server, so no measured accuracy is available"
        ),
        "license": "Qwen RESEARCH LICENSE AGREEMENT: non-commercial research use only",
    }
