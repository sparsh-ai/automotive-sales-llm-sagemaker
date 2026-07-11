import pytest
from pydantic import ValidationError

from automotive_sales_llm.contracts import ExampleManifest, SftRecord


def test_sft_record_matches_sagemaker_prompt_completion_contract() -> None:
    record = SftRecord(prompt="Summarize the conversation", completion="Needs an SUV.")

    assert record.model_dump() == {
        "prompt": "Summarize the conversation",
        "completion": "Needs an SUV.",
    }


def test_sft_record_rejects_blank_content() -> None:
    with pytest.raises(ValidationError):
        SftRecord(prompt=" ", completion="Needs an SUV.")


def test_example_manifest_keeps_evaluation_fields_out_of_model_record() -> None:
    manifest = ExampleManifest(
        example_id="train-summary-0001",
        task_type="summarization",
        scenario_family="train-suv-research",
        difficulty="standard",
        facts={"vehicle": "Northstar Trail LX", "budget_usd": 42000},
        required_slots=["vehicle", "budget"],
        prohibited_claims=["credit approval"],
        split="train",
    )

    assert manifest.split == "train"
    assert manifest.required_slots == ["vehicle", "budget"]


def test_example_manifest_rejects_unknown_task_type() -> None:
    with pytest.raises(ValidationError):
        ExampleManifest(
            example_id="train-other-0001",
            task_type="other",
            scenario_family="train-other",
            difficulty="standard",
            facts={"vehicle": "Northstar Trail LX"},
            required_slots=["vehicle"],
            prohibited_claims=[],
            split="train",
        )
