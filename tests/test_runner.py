import json
from pathlib import Path

from automotive_sales_llm.dataset import DatasetCounts, generate_dataset
from automotive_sales_llm.export import write_dataset
from automotive_sales_llm.runner import evaluate_predictions


def test_evaluate_predictions_writes_aggregate_and_slice_metrics(tmp_path: Path) -> None:
    dataset = generate_dataset(seed=42, counts=DatasetCounts(train=6, validation=6, test=6))
    write_dataset(dataset=dataset, output_dir=tmp_path / "data", seed=42)
    predictions_path = tmp_path / "predictions.jsonl"
    predictions_path.write_text(
        "\n".join(
            json.dumps(
                {"example_id": item.manifest.example_id, "output": item.record.completion}
            )
            for item in dataset["test"]
        )
        + "\n"
    )
    output_path = tmp_path / "metrics.json"

    report = evaluate_predictions(
        predictions_path=predictions_path,
        manifests_path=tmp_path / "data" / "manifests" / "test.jsonl",
        output_path=output_path,
        system_name="oracle-contract-check",
    )

    assert report["aggregate"]["schema_validity"] == 1.0
    assert sorted(report["by_task"]) == ["follow_up", "personalized_response", "summarization"]
    assert output_path.is_file()
