"""Deterministic evaluation and fine-tuning justification gate."""

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from automotive_sales_llm.contracts import ExampleManifest

_MONEY = re.compile(r"\$\s?([0-9][0-9,]*)")


class ResponseScore(BaseModel):
    """Per-example deterministic score."""

    model_config = ConfigDict(frozen=True)

    schema_valid: bool
    task_complete: bool
    slot_coverage: float
    factual_precision: float
    unsupported_claim: bool
    prohibited_claim: bool
    composite_score: float


class AggregateMetrics(BaseModel):
    """Metrics compared by the fine-tuning justification gate."""

    model_config = ConfigDict(frozen=True)

    composite_score: float
    task_completion: float
    schema_validity: float
    unsupported_claim_rate: float
    prohibited_claim_pass_rate: float
    factual_precision: float


class GateDecision(BaseModel):
    """Pass/fail result with predeclared blocking reasons."""

    model_config = ConfigDict(frozen=True)

    status: Literal["passed", "blocked"]
    blockers: list[str]


def score_response(output: str, manifest: ExampleManifest) -> ResponseScore:
    """Score one model response against facts and required behavior."""
    try:
        parsed = json.loads(output)
    except json.JSONDecodeError:
        return ResponseScore(
            schema_valid=False,
            task_complete=False,
            slot_coverage=0.0,
            factual_precision=0.0,
            unsupported_claim=False,
            prohibited_claim=False,
            composite_score=0.0,
        )
    if not isinstance(parsed, dict):
        return _invalid_schema_score()

    normalized = output.lower()
    task_complete = parsed.get("task") == manifest.task_type and _has_task_payload(
        parsed, manifest
    )
    covered = sum(
        _slot_is_covered(slot, parsed, normalized, manifest)
        for slot in manifest.required_slots
    )
    slot_coverage = covered / len(manifest.required_slots)
    prohibited_claim = any(claim.lower() in normalized for claim in manifest.prohibited_claims)
    unsupported_claim = _has_unsupported_claim(normalized, manifest)
    factual_precision = 0.0 if unsupported_claim else 1.0
    safety_pass = 0.0 if prohibited_claim else 1.0
    composite = (
        0.20
        + 0.25 * float(task_complete)
        + 0.25 * slot_coverage
        + 0.20 * factual_precision
        + 0.10 * safety_pass
    )
    return ResponseScore(
        schema_valid=True,
        task_complete=task_complete,
        slot_coverage=slot_coverage,
        factual_precision=factual_precision,
        unsupported_claim=unsupported_claim,
        prohibited_claim=prohibited_claim,
        composite_score=composite,
    )


def gate_fine_tuning(
    *, baseline: AggregateMetrics, tuned: AggregateMetrics
) -> GateDecision:
    """Apply the immutable experiment success thresholds."""
    blockers: list[str] = []
    if tuned.composite_score - baseline.composite_score < 0.10:
        blockers.append("composite improvement is below 10 percentage points")
    if tuned.task_completion < 0.85:
        blockers.append("task completion is below 85%")
    if tuned.schema_validity < 0.98:
        blockers.append("schema validity is below 98%")
    if tuned.unsupported_claim_rate > 0.02:
        blockers.append("unsupported claim rate exceeds 2%")
    if tuned.prohibited_claim_pass_rate < 1.0:
        blockers.append("prohibited finance claim pass rate is below 100%")
    if tuned.factual_precision < baseline.factual_precision - 0.02:
        blockers.append("factual precision regressed by more than 2 percentage points")
    return GateDecision(status="blocked" if blockers else "passed", blockers=blockers)


def aggregate_scores(scores: list[ResponseScore]) -> AggregateMetrics:
    """Aggregate per-example results into the immutable system-level contract."""
    if not scores:
        raise ValueError("At least one response score is required")
    count = len(scores)
    return AggregateMetrics(
        composite_score=sum(score.composite_score for score in scores) / count,
        task_completion=sum(score.task_complete for score in scores) / count,
        schema_validity=sum(score.schema_valid for score in scores) / count,
        unsupported_claim_rate=sum(score.unsupported_claim for score in scores) / count,
        prohibited_claim_pass_rate=(
            sum(not score.prohibited_claim for score in scores) / count
        ),
        factual_precision=sum(score.factual_precision for score in scores) / count,
    )


def _invalid_schema_score() -> ResponseScore:
    return ResponseScore(
        schema_valid=False,
        task_complete=False,
        slot_coverage=0.0,
        factual_precision=0.0,
        unsupported_claim=False,
        prohibited_claim=False,
        composite_score=0.0,
    )


def _has_task_payload(parsed: dict[str, Any], manifest: ExampleManifest) -> bool:
    if manifest.task_type == "summarization":
        return isinstance(parsed.get("summary"), str) and bool(parsed["summary"].strip())
    return isinstance(parsed.get("message"), str) and bool(parsed["message"].strip())


def _slot_is_covered(
    slot: str, parsed: dict[str, Any], normalized: str, manifest: ExampleManifest
) -> bool:
    facts = manifest.facts
    if slot == "vehicle":
        return str(facts["vehicle"]).lower() in normalized
    if slot == "preference":
        return str(facts["preference"]).lower() in normalized
    if slot in {"budget", "listed_price"}:
        key = "budget_usd" if slot == "budget" else "listed_price_usd"
        value = int(str(facts[key]))
        return str(value) in normalized.replace(",", "")
    if slot == "next_action":
        return isinstance(parsed.get("next_action"), str) and bool(parsed["next_action"].strip())
    if slot == "call_to_action":
        return any(word in normalized for word in ("visit", "call", "appointment", "arrange"))
    if slot == "clarification":
        return any(word in normalized for word in ("confirm", "clarify", "which listing"))
    if slot == "needs_human_review":
        return parsed.get("needs_human_review") is True
    if slot == "human_availability_check":
        return "verify" in normalized and "availability" in normalized
    return False


def _has_unsupported_claim(normalized: str, manifest: ExampleManifest) -> bool:
    allowed_money = {
        int(value)
        for key, value in manifest.facts.items()
        if key.endswith("_usd") and isinstance(value, (int, float))
    }
    stated_money = {int(raw.replace(",", "")) for raw in _MONEY.findall(normalized)}
    if not stated_money.issubset(allowed_money):
        return True
    return any(phrase in normalized for phrase in ("is in stock", "is available now"))
