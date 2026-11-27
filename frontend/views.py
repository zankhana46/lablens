"""Turn tool results into what the page shows. Pure functions: no Gradio, no network, so they are tested directly.

The page never says more than the tool result does. A flag is shown with a plain-language explanation, an invalid
answer is shown as invalid, and accuracy numbers are copied from `model_info` (which reads results/), never typed here.
"""

from __future__ import annotations

from typing import Any

from rdkit import Chem, RDLogger
from rdkit.Chem import Draw

RDLogger.DisableLog("rdApp.*")

QUESTION_LABELS = {
    "ic50": "IC50",
    "max_inhibition": "Maximum inhibition",
    "complete": "Curve complete (both plateaus reached)",
    "most_potent": "Most potent compound in the plot",
}
FLAG_HELP = {
    "invalid_smiles": "the answer is not a valid SMILES string",
    "not_a_single_smiles_string": "the answer was not a single SMILES string",
    "truncated_answer": "the model ran out of room and the answer is cut off",
    "empty_answer": "the model gave no answer",
    "invalid_json": "the answer was not valid JSON of the expected shape",
    "wrong_compound": "the answer is about a different compound than the one asked",
    "implausible_magnitude": "the IC50 is far outside what any assay reports, so it is almost certainly wrong",
    "implausible_value": "the value is far outside any plausible measurement, so it is almost certainly wrong",
}
SIDE_NAMES = {"a": "first image", "b": "second image"}
STRUCTURE_SIZE = (360, 260)


def explain_flag(flag: str) -> str:
    """'ic50:invalid_json' -> 'IC50: the answer was not valid JSON ...'; 'b:invalid_smiles' -> 'second image: ...'."""
    prefix, _, name = flag.rpartition(":")
    help_text = FLAG_HELP.get(name, name.replace("_", " "))
    if not prefix:
        return help_text
    label = SIDE_NAMES.get(prefix) or QUESTION_LABELS.get(prefix) or prefix.replace("_", " ")
    return f"{label}: {help_text}"


def flags_markdown(flags: list[str]) -> str:
    if not flags:
        return "No automatic warnings. (That does not mean the answer is right.)"
    return "**Warnings**\n\n" + "\n".join(f"- {explain_flag(f)}" for f in flags)


def draw_smiles(smiles: str | None):
    """A picture of a SMILES string for comparison with the uploaded image, or None if it does not parse."""
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return Draw.MolToImage(mol, size=STRUCTURE_SIZE) if mol is not None else None


def percent(interval: dict) -> str:
    return f"{interval['estimate'] * 100:.1f}% ({interval['low'] * 100:.1f}-{interval['high'] * 100:.1f})"


# ---------------------------------------------------------------- one tool result at a time


def smiles_view(data: dict) -> dict:
    """What the molecule tab shows for an image_to_smiles result."""
    if data["valid"]:
        status = "Valid SMILES (RDKit can read it). That does not mean it is the right molecule."
    else:
        status = f"**Not valid.** {data.get('note') or 'RDKit cannot read the answer.'}"
    return {
        "status": status,
        "smiles": data["smiles"] or data["raw"],
        "canonical": data["canonical_smiles"] or "",
        "formula": data["formula"] or "",
        "picture": draw_smiles(data["canonical_smiles"]),
        "flags": flags_markdown(data["flags"]),
        "caveat": data["caveat"],
    }


def answer_text(kind: str, block: dict) -> str:
    """One dose-response answer in words, or the raw text when it did not parse."""
    answer = block["answer"]
    if answer is None:
        return block["raw"][:120]
    if kind == "ic50":
        if answer["status"] == "cannot_determine":
            return "cannot be determined from the plot"
        return f"{answer['ic50']:g} {answer['unit']}"
    if kind == "max_inhibition":
        return f"{answer['max_inhibition']:g} %"
    if kind == "complete":
        return "complete" if answer["complete"] else "not complete"
    return str(answer["most_potent"])


def dose_rows(data: dict) -> list[list[str]]:
    """Rows [question, answer, check, note] for the four dose-response answers."""
    rows = []
    for kind, label in QUESTION_LABELS.items():
        block = data[kind]
        notes = []
        if not block["valid"]:
            notes.append("answer did not parse")
        if block.get("answers_the_asked_compound") is False:
            notes.append("about a different compound")
        if block["truncated"]:
            notes.append("cut off")
        rows.append([label, answer_text(kind, block), "ok" if block["valid"] else "invalid", "; ".join(notes)])
    return rows


def compare_view(data: dict) -> dict:
    if data["same_molecule"] is None:
        summary = f"**No comparison.** {data['warning']}"
    elif data["same_molecule"]:
        summary = f"**Same molecule** according to the model's two readings (Tanimoto {data['tanimoto']:.2f})."
    else:
        summary = f"**Different molecules** according to the model's two readings (Tanimoto {data['tanimoto']:.2f})."
    return {
        "summary": summary,
        "smiles_a": data["a"]["smiles"] or data["a"]["raw"],
        "smiles_b": data["b"]["smiles"] or data["b"]["raw"],
        "picture_a": draw_smiles(data["a"]["canonical_smiles"]),
        "picture_b": draw_smiles(data["b"]["canonical_smiles"]),
        "flags": flags_markdown(data["flags"]),
        "caveat": data["caveat"],
    }


# ---------------------------------------------------------------- the About tab and the banner


def measured_lines(measured: dict[str, Any] | None) -> list[str]:
    if not measured:
        return ["Measured accuracy is not available in this deployment (the results folder was not found)."]
    lines = []
    for name, m in measured.items():
        if name.startswith("task_a"):
            lines.append(
                f"- **{m['test_set']}** ({m['items']} items): valid SMILES {percent(m['valid'])}, "
                f"exact match {percent(m['exact'])}, mean Tanimoto {m['tanimoto']['estimate']:.3f}"
            )
        else:
            lines.append(f"- **{m['test_set']}** ({m['items']} items): correct {percent(m['correct'])}")
            by_type = ", ".join(f"{t} {percent(v)}" for t, v in m["correct_by_question_type"].items())
            lines.append(f"  - by question type: {by_type}")
    return lines


def banner(info: dict) -> str:
    measured = info.get("measured") or {}
    parts = ["**Research demo.** Answers are predictions from a small model, not ground truth."]
    a = measured.get("task_a")
    real = measured.get("task_a_real")
    if a and real:
        parts.append(
            f"Exact-match rate for reading a molecule drawing: {percent(a['exact'])} on synthetic drawings, "
            f"{percent(real['exact'])} on real patent drawings."
        )
    return " ".join(parts)


def about_markdown(info: dict) -> str:
    base = info["base_model"]
    adapters = "\n".join(
        f"- `{name}`: hub repo `{a['hub_repo']}`, weights sha256 `{(a['adapter_sha256'] or 'unknown')[:12]}`"
        for name, a in info["adapters"].items()
    )
    status = "reachable" if info["server_reachable"] else "not reachable"
    return "\n".join(
        [
            "### Model",
            f"Base model `{base['id']}` at revision `{base['revision'][:12]}`, with two LoRA adapters:",
            adapters,
            f"Model server: {status}.",
            "",
            "### Measured accuracy",
            "Strict scoring on held-out test sets, with 95% intervals.",
            *measured_lines(info["measured"]),
            "",
            "Trained on synthetic images only; performance on real assay figures was not measured.",
            f"Licence: {info['license']}.",
        ]
    )
