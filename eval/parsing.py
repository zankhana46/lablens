"""Turn raw model output into something scorable, in strict or lenient mode.

strict  : the output must be exactly what the prompt asked for, nothing else.
lenient : unwrap chatty output (prose, code fences) but apply the SAME checks to
          what is found. It forgives wrapping, never wrong content.
Comparing the two tells us whether a model cannot do the task or cannot follow the format.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import ValidationError
from rdkit import Chem, RDLogger

from schemas import ANSWER_MODELS, _Answer

RDLogger.DisableLog("rdApp.*")

_EDGE_PUNCT = "\"'`,;:"
# Lenient mode scans prose, where words like "I" (iodine) or "No" are valid SMILES. Requiring a few heavy
# atoms avoids that; every true answer in our data has at least 10, so no real answer is excluded.
MIN_LENIENT_HEAVY_ATOMS = 3


def _looks_like_answer(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles) if smiles else None
    return mol is not None and mol.GetNumHeavyAtoms() >= MIN_LENIENT_HEAVY_ATOMS


def parse_smiles(text: str, lenient: bool) -> str | None:
    """The SMILES string the output commits to, or None if there is no usable answer.
    The returned string may still be invalid chemistry; validity is a separate metric."""
    text = text.strip()
    if not lenient:
        return text if text and not re.search(r"\s|`", text) else None
    tokens = [t.strip(_EDGE_PUNCT) for t in text.replace("`", " ").split()]
    tokens = [t[:-1] if t.endswith(".") else t for t in tokens]  # sentence-final period, not a fragment dot
    valid = [t for t in tokens if _looks_like_answer(t)]
    return max(valid, key=len) if valid else None


def extract_json_object(text: str) -> str | None:
    """First balanced {...} in the text, ignoring braces inside JSON strings."""
    start = text.find("{")
    while start != -1:
        depth, in_str, escaped = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
        start = text.find("{", start + 1)
    return None


@dataclass(frozen=True)
class ParsedAnswer:
    answer: _Answer | None
    error: str | None  # None when answer is set


def parse_answer(text: str, question_type: str, lenient: bool) -> ParsedAnswer:
    model = ANSWER_MODELS[question_type]
    candidate = extract_json_object(text) if lenient else text.strip()
    if candidate is None:
        return ParsedAnswer(None, "no JSON object found")
    try:
        return ParsedAnswer(model.model_validate_json(candidate, strict=True), None)
    except ValidationError as e:
        return ParsedAnswer(None, e.errors()[0]["type"])
