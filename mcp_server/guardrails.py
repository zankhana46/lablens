"""Output checks that turn a tool result into a list of flags. A flag warns the caller; it never changes the answer.

The format checks (valid SMILES, valid JSON of the right shape, the right compound) happen in tools.py. This file adds
what the format cannot see: truncated answers, and values so far outside any plausible assay that they are almost
certainly wrong.

The two sanity ranges are deliberately wide and were chosen against the data, not fitted to accuracy:
  * max inhibition: the ground truth itself spans -4.3 to 105.0 because measurements are noisy, and 14% of the model's
    test answers fall outside 0-100, so a 0-100 rule would flag correct answers. The flag starts at -25 and 125.
  * IC50: ground truth spans 1.4e-11 to 6.3e-4 M and the model's test answers 5.7e-12 to 1.2e-3 M. The flag starts
    outside 1e-13 to 1e-2 M, far beyond anything an assay reports.
None of the fine-tuned model's 1,200 test answers trips either flag, so they are sanity checks and say nothing about
how accurate an answer is.
"""

from __future__ import annotations

IC50_SANITY_MOLAR = (1e-13, 1e-2)
MAX_INHIBITION_SANITY = (-25.0, 125.0)
UNIT_FACTOR = {"nM": 1e-9, "uM": 1e-6, "M": 1.0}  # tests/test_guardrails.py checks this against the data module's table


def smiles_flags(read: dict) -> list[str]:
    """Flags for one structure read (the dict tools.read_structure returns)."""
    flags = []
    if read["smiles"] is None:
        flags.append("not_a_single_smiles_string")
    elif not read["valid"]:
        flags.append("invalid_smiles")
    if read["truncated"]:
        flags.append("truncated_answer")
    return flags


def dose_response_flags(blocks: dict[str, dict]) -> list[str]:
    """Flags for the four answer blocks of analyze_dose_response, keyed by question type."""
    flags = []
    for kind, block in blocks.items():
        if not block["valid"]:
            flags.append(f"{kind}:invalid_json")
        if block["truncated"]:
            flags.append(f"{kind}:truncated_answer")
        if block.get("answers_the_asked_compound") is False:
            flags.append(f"{kind}:wrong_compound")
    ic50 = blocks["ic50"]["answer"]
    if ic50 and ic50["status"] == "ok":
        molar = ic50["ic50"] * UNIT_FACTOR[ic50["unit"]]
        if not IC50_SANITY_MOLAR[0] <= molar <= IC50_SANITY_MOLAR[1]:
            flags.append("ic50:implausible_magnitude")
    inhibition = blocks["max_inhibition"]["answer"]
    if inhibition and not MAX_INHIBITION_SANITY[0] <= inhibition["max_inhibition"] <= MAX_INHIBITION_SANITY[1]:
        flags.append("max_inhibition:implausible_value")
    return flags


def figure_flags(answer: str, truncated: bool) -> list[str]:
    flags = []
    if not answer.strip():
        flags.append("empty_answer")
    if truncated:
        flags.append("truncated_answer")
    return flags


def compare_flags(first: dict, second: dict) -> list[str]:
    """Flags for compare_molecules: each side's flags, prefixed with the side it came from."""
    return [f"{side}:{flag}" for side, read in (("a", first), ("b", second)) for flag in smiles_flags(read)]
