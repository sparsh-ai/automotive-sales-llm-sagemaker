import json

from automotive_sales_llm.dataset import DatasetCounts, generate_dataset


def test_generate_dataset_produces_exact_split_counts() -> None:
    dataset = generate_dataset(seed=42, counts=DatasetCounts(train=2000, validation=250, test=300))

    assert len(dataset["train"]) == 2000
    assert len(dataset["validation"]) == 250
    assert len(dataset["test"]) == 300


def test_generate_dataset_is_deterministic_for_a_fixed_seed() -> None:
    counts = DatasetCounts(train=9, validation=6, test=6)

    first = generate_dataset(seed=42, counts=counts)
    second = generate_dataset(seed=42, counts=counts)

    assert first == second


def test_scenario_families_do_not_cross_splits() -> None:
    dataset = generate_dataset(seed=42, counts=DatasetCounts(train=60, validation=30, test=30))
    families = {
        split: {example.manifest.scenario_family for example in examples}
        for split, examples in dataset.items()
    }

    assert families["train"].isdisjoint(families["validation"])
    assert families["train"].isdisjoint(families["test"])
    assert families["validation"].isdisjoint(families["test"])


def test_generated_records_are_unique_and_keep_evaluation_metadata_out_of_prompts() -> None:
    dataset = generate_dataset(seed=42, counts=DatasetCounts(train=30, validation=15, test=15))
    examples = [example for split in dataset.values() for example in split]
    ids = {example.manifest.example_id for example in examples}

    assert len(ids) == len(examples)
    for example in examples:
        assert "example_id" not in example.record.prompt
        assert "scenario_family" not in example.record.prompt
        assert "split" not in example.record.prompt
        parsed_completion = json.loads(example.record.completion)
        assert parsed_completion["task"] == example.manifest.task_type
        assert "credit approved" not in example.record.completion.lower()
