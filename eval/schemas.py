"""Answer schemas for Task B: the exact JSON each question type must return.

These are the contract between the model, the scorer and (later) the MCP server.
`extra="forbid"` rejects unexpected keys; strict parsing (see parsing.py) rejects
wrong types such as "0.31" for a number.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Unit = Literal["nM", "uM", "M"]
Number = Field(allow_inf_nan=False)


class _Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")


class IC50Answer(_Answer):
    status: Literal["ok", "cannot_determine"]
    compound: str
    ic50: float | None = Number
    unit: Unit | None

    @model_validator(mode="after")
    def _consistent(self) -> IC50Answer:
        if self.status == "ok" and (self.ic50 is None or self.unit is None or self.ic50 <= 0):
            raise ValueError("status ok needs a positive ic50 and a unit")
        if self.status == "cannot_determine" and (self.ic50 is not None or self.unit is not None):
            raise ValueError("cannot_determine needs null ic50 and unit")
        return self


class MaxInhibitionAnswer(_Answer):
    status: Literal["ok"]
    compound: str
    max_inhibition: float = Number


class CompleteAnswer(_Answer):
    status: Literal["ok"]
    compound: str
    complete: bool


class MostPotentAnswer(_Answer):
    status: Literal["ok"]
    most_potent: str


ANSWER_MODELS: dict[str, type[_Answer]] = {
    "ic50": IC50Answer,
    "max_inhibition": MaxInhibitionAnswer,
    "complete": CompleteAnswer,
    "most_potent": MostPotentAnswer,
}
