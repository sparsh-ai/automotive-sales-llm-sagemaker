"""Validated local and SageMaker-facing dataset contracts."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
TaskType = Literal["summarization", "personalized_response", "follow_up"]
Difficulty = Literal["standard", "hard", "insufficient_information"]
Split = Literal["train", "validation", "test"]
FactValue = str | int | float | bool


class SftRecord(BaseModel):
    """The prompt/completion JSONL shape accepted by SageMaker SFT."""

    model_config = ConfigDict(extra="forbid")

    prompt: NonBlank
    completion: NonBlank


class ExampleManifest(BaseModel):
    """Evaluation-only metadata stored separately from the model input record."""

    model_config = ConfigDict(extra="forbid")

    example_id: NonBlank
    task_type: TaskType
    scenario_family: NonBlank
    difficulty: Difficulty
    facts: dict[NonBlank, FactValue] = Field(min_length=1)
    required_slots: list[NonBlank] = Field(min_length=1)
    prohibited_claims: list[NonBlank]
    split: Split
