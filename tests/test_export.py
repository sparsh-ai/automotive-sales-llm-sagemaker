import json
from pathlib import Path

from automotive_sales_llm.dataset import DatasetCounts, generate_dataset
from automotive_sales_llm.export import validate_export, write_dataset


def test_write_dataset_creates_sft_manifests_and_checksums(tmp_path: Path) -> None:
    dataset = generate_dataset(seed=42, counts=DatasetCounts(train=9, validation=6, test=6))

    report = write_dataset(dataset=dataset, output_dir=tmp_path, seed=42)

    assert (tmp_path / "sft" / "train.jsonl").is_file()
    assert (tmp_path / "manifests" / "test.jsonl").is_file()
    assert report["counts"] == {"train": 9, "validation": 6, "test": 6}
    assert len(report["files"]["sft/train.jsonl"]["sha256"]) == 64

    first_record = json.loads((tmp_path / "sft" / "train.jsonl").read_text().splitlines()[0])
    assert sorted(first_record) == ["completion", "prompt"]


def test_validate_export_accepts_an_untampered_dataset(tmp_path: Path) -> None:
    dataset = generate_dataset(seed=42, counts=DatasetCounts(train=9, validation=6, test=6))
    write_dataset(dataset=dataset, output_dir=tmp_path, seed=42)

    validation = validate_export(tmp_path)

    assert validation["status"] == "passed"
    assert validation["errors"] == []


def test_validate_export_detects_modified_training_data(tmp_path: Path) -> None:
    dataset = generate_dataset(seed=42, counts=DatasetCounts(train=9, validation=6, test=6))
    write_dataset(dataset=dataset, output_dir=tmp_path, seed=42)
    train_path = tmp_path / "sft" / "train.jsonl"
    train_path.write_text(train_path.read_text() + "{}\n")

    validation = validate_export(tmp_path)

    assert validation["status"] == "blocked"
    assert any("checksum mismatch" in error for error in validation["errors"])
