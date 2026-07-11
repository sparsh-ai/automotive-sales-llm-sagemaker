"""Prediction-file evaluation with aggregate and slice reports."""

import json
from pathlib import Path
from typing import TypedDict, cast

from pydantic import BaseModel, ConfigDict

from automotive_sales_llm.contracts import ExampleManifest
from automotive_sales_llm.evaluation import ResponseScore, aggregate_scores, score_response


class PredictionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    example_id: str
    output: str


class EvaluationReport(TypedDict):
    schema_version: int
    system_name: str
    example_count: int
    aggregate: dict[str, float]
    by_task: dict[str, dict[str, float]]
    by_difficulty: dict[str, dict[str, float]]


def evaluate_predictions(
    *,
    predictions_path: Path,
    manifests_path: Path,
    output_path: Path,
    system_name: str,
) -> EvaluationReport:
    """Score a complete prediction file and persist a reproducible report."""
    manifests = [
        ExampleManifest.model_validate_json(line)
        for line in manifests_path.read_text(encoding="utf-8").splitlines()
    ]
    predictions = [
        PredictionRecord.model_validate_json(line)
        for line in predictions_path.read_text(encoding="utf-8").splitlines()
    ]
    prediction_map = {item.example_id: item.output for item in predictions}
    if len(prediction_map) != len(predictions):
        raise ValueError("Prediction file contains duplicate example IDs")
    expected_ids = {item.example_id for item in manifests}
    if set(prediction_map) != expected_ids:
        raise ValueError("Prediction IDs must exactly match the evaluation manifest")

    scored = [
        (manifest, score_response(prediction_map[manifest.example_id], manifest))
        for manifest in manifests
    ]
    report: EvaluationReport = {
        "schema_version": 1,
        "system_name": system_name,
        "example_count": len(scored),
        "aggregate": _metrics([score for _, score in scored]),
        "by_task": _slice_metrics(scored, "task_type"),
        "by_difficulty": _slice_metrics(scored, "difficulty"),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def _slice_metrics(
    scored: list[tuple[ExampleManifest, ResponseScore]], field: str
) -> dict[str, dict[str, float]]:
    values = sorted({str(getattr(manifest, field)) for manifest, _ in scored})
    return {
        value: _metrics(
            [score for manifest, score in scored if str(getattr(manifest, field)) == value]
        )
        for value in values
    }


def _metrics(scores: list[ResponseScore]) -> dict[str, float]:
    return cast(dict[str, float], aggregate_scores(scores).model_dump())
