"""Score ONE model output against ONE gold answer. Aggregation over datasets lives elsewhere.

Task A (molecule image -> SMILES): validity, exact match (with / without stereo), Tanimoto.
Task B (plot QA -> JSON): format compliance and per-question-type correctness.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

# The unit table lives in data/ (single source of truth). Add it to the path so that running a script
# from eval/ works the same as under pytest, which configures the path itself.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "data"))

from dose_response_truth import UNIT_FACTOR  # noqa: E402
from parsing import parse_answer, parse_smiles  # noqa: E402

IC50_TOLERANCE_LOG = 0.3  # log10 units; correct if within this of the true IC50
MAX_INHIBITION_TOLERANCE = 5.0  # percentage points
MORGAN_RADIUS, MORGAN_BITS = 2, 2048
_EPS = 1e-9
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)


# ---------------------------------------------------------------- Task A


@dataclass(frozen=True)
class SmilesScore:
    format_ok: bool  # the output contained a single answer string (strict) or a findable one (lenient)
    valid: bool  # RDKit can parse it
    exact: bool  # same molecule, stereochemistry included
    exact_no_stereo: bool  # same molecule, stereochemistry ignored
    tanimoto: float  # Morgan similarity to the gold; 0 when there is no valid prediction


_NO_SMILES = SmilesScore(format_ok=False, valid=False, exact=False, exact_no_stereo=False, tanimoto=0.0)


def _canonical(mol: Chem.Mol, stereo: bool) -> str:
    return Chem.MolToSmiles(mol, isomericSmiles=stereo)


def score_smiles(output: str, gold_smiles: str, lenient: bool) -> SmilesScore:
    gold = Chem.MolFromSmiles(gold_smiles)
    if gold is None:
        raise ValueError(f"gold SMILES does not parse: {gold_smiles!r}")
    predicted = parse_smiles(output, lenient)
    if predicted is None:
        return _NO_SMILES
    mol = Chem.MolFromSmiles(predicted)
    if mol is None:
        return SmilesScore(format_ok=True, valid=False, exact=False, exact_no_stereo=False, tanimoto=0.0)
    similarity = DataStructs.TanimotoSimilarity(_MORGAN.GetFingerprint(mol), _MORGAN.GetFingerprint(gold))
    return SmilesScore(
        format_ok=True,
        valid=True,
        exact=_canonical(mol, True) == _canonical(gold, True),
        exact_no_stereo=_canonical(mol, False) == _canonical(gold, False),
        tanimoto=similarity,
    )


# ---------------------------------------------------------------- Task B


@dataclass(frozen=True)
class AnswerScore:
    format_ok: bool  # parsed and satisfied the schema for this question type
    correct: bool  # format_ok and the content is right
    gold_answerable: bool | None  # IC50 questions only: could the gold be read from the plot?
    abstained: bool | None  # IC50 questions only: did the model say cannot_determine? (None if format failed)
    log_error: float | None  # IC50 questions only: |log10(predicted / true)| when both are values


_FORMAT_FAILURE = AnswerScore(format_ok=False, correct=False, gold_answerable=None, abstained=None, log_error=None)


def ic50_log_error(predicted: float, predicted_unit: str, gold: float, gold_unit: str) -> float:
    """|log10| ratio between two IC50 values given in (possibly different) axis units."""
    return abs(math.log10((predicted * UNIT_FACTOR[predicted_unit]) / (gold * UNIT_FACTOR[gold_unit])))


def score_answer(output: str, question_type: str, gold: dict, compound: str | None, lenient: bool) -> AnswerScore:
    """`gold` is the true answer dict; `compound` is the compound the question asks about (None for most_potent)."""
    parsed = parse_answer(output, question_type, lenient)
    if parsed.answer is None:
        return AnswerScore(
            format_ok=False,
            correct=False,
            gold_answerable=(gold["status"] == "ok") if question_type == "ic50" else None,
            abstained=None,
            log_error=None,
        )
    a = parsed.answer
    if question_type == "most_potent":
        return AnswerScore(True, a.most_potent == gold["most_potent"], None, None, None)

    same_compound = a.compound == compound
    if question_type == "ic50":
        answerable = gold["status"] == "ok"
        abstained = a.status == "cannot_determine"
        if not answerable:
            return AnswerScore(True, same_compound and abstained, False, abstained, None)
        if abstained:
            return AnswerScore(True, False, True, True, None)
        error = ic50_log_error(a.ic50, a.unit, gold["ic50"], gold["unit"])
        return AnswerScore(True, same_compound and error <= IC50_TOLERANCE_LOG + _EPS, True, False, error)
    if question_type == "max_inhibition":
        close = abs(a.max_inhibition - gold["max_inhibition"]) <= MAX_INHIBITION_TOLERANCE + _EPS
        return AnswerScore(True, same_compound and close, None, None, None)
    if question_type == "complete":
        return AnswerScore(True, same_compound and a.complete == gold["complete"], None, None, None)
    raise ValueError(f"unknown question type: {question_type}")
