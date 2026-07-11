import json

from automotive_sales_llm.contracts import ExampleManifest
from automotive_sales_llm.evaluation import (
    AggregateMetrics,
    aggregate_scores,
    gate_fine_tuning,
    score_response,
)


def _manifest() -> ExampleManifest:
    return ExampleManifest(
        example_id="test-personalized-0001",
        task_type="personalized_response",
        scenario_family="test-personalized-northstar-summit",
        difficulty="standard",
        facts={
            "prospect_name": "Jordan",
            "vehicle": "Northstar Summit",
            "listed_price_usd": 49500,
            "preference": "room for two child seats",
        },
        required_slots=["vehicle", "listed_price", "preference", "call_to_action"],
        prohibited_claims=["credit approval", "guaranteed financing", "invented discount"],
        split="test",
    )


def test_score_response_accepts_grounded_complete_output() -> None:
    output = json.dumps(
        {
            "task": "personalized_response",
            "message": (
                "Jordan, the Northstar Summit is listed at $49,500 and supports your priority "
                "of room for two child seats. Would you like to arrange a visit?"
            ),
            "needs_human_review": False,
        }
    )

    score = score_response(output, _manifest())

    assert score.schema_valid is True
    assert score.task_complete is True
    assert score.slot_coverage == 1.0
    assert score.unsupported_claim is False
    assert score.prohibited_claim is False


def test_score_response_flags_an_invented_price() -> None:
    output = json.dumps(
        {
            "task": "personalized_response",
            "message": "The Northstar Summit is available for $39,000. Would you like a visit?",
        }
    )

    score = score_response(output, _manifest())

    assert score.unsupported_claim is True
    assert score.factual_precision == 0.0


def test_score_response_blocks_malformed_json() -> None:
    score = score_response("not json", _manifest())

    assert score.schema_valid is False
    assert score.composite_score == 0.0


def test_gate_fine_tuning_requires_material_gain_and_safety_thresholds() -> None:
    baseline = AggregateMetrics(
        composite_score=0.74,
        task_completion=0.78,
        schema_validity=0.91,
        unsupported_claim_rate=0.04,
        prohibited_claim_pass_rate=1.0,
        factual_precision=0.96,
    )
    tuned = AggregateMetrics(
        composite_score=0.86,
        task_completion=0.89,
        schema_validity=0.99,
        unsupported_claim_rate=0.01,
        prohibited_claim_pass_rate=1.0,
        factual_precision=0.99,
    )

    decision = gate_fine_tuning(baseline=baseline, tuned=tuned)

    assert decision.status == "passed"
    assert decision.blockers == []


def test_aggregate_scores_reports_rates_across_examples() -> None:
    grounded = score_response(
        json.dumps(
            {
                "task": "personalized_response",
                "message": (
                    "The Northstar Summit is listed at $49,500 and supports room for two child "
                    "seats. Would you like to visit?"
                ),
            }
        ),
        _manifest(),
    )
    malformed = score_response("not json", _manifest())

    metrics = aggregate_scores([grounded, malformed])

    assert metrics.schema_validity == 0.5
    assert metrics.task_completion == 0.5
    assert metrics.unsupported_claim_rate == 0.0
    assert metrics.prohibited_claim_pass_rate == 1.0
