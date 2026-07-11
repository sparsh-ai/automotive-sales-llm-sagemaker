"""Versioned JSONL export and integrity validation."""

import hashlib
import json
from pathlib import Path
from typing import TypedDict, TypeVar, cast

from pydantic import BaseModel, ValidationError

from automotive_sales_llm.contracts import ExampleManifest, SftRecord, Split
from automotive_sales_llm.dataset import GeneratedExample

_SPLITS: tuple[Split, ...] = ("train", "validation", "test")
ModelT = TypeVar("ModelT", bound=BaseModel)


class FileMetadata(TypedDict):
    sha256: str
    bytes: int


class ExportReport(TypedDict):
    schema_version: int
    seed: int
    counts: dict[Split, int]
    files: dict[str, FileMetadata]


class ValidationReport(TypedDict):
    status: str
    errors: list[str]


def write_dataset(
    *, dataset: dict[Split, list[GeneratedExample]], output_dir: Path, seed: int
) -> ExportReport:
    """Write model-facing and evaluation-only JSONL files with checksums."""
    sft_dir = output_dir / "sft"
    manifest_dir = output_dir / "manifests"
    sft_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    files: dict[str, FileMetadata] = {}
    counts: dict[Split, int] = {}
    for split in _SPLITS:
        examples = dataset[split]
        counts[split] = len(examples)
        outputs = {
            f"sft/{split}.jsonl": [example.record.model_dump_json() for example in examples],
            f"manifests/{split}.jsonl": [
                example.manifest.model_dump_json() for example in examples
            ],
        }
        for relative_path, lines in outputs.items():
            path = output_dir / relative_path
            content = "\n".join(lines) + "\n"
            path.write_text(content, encoding="utf-8")
            files[relative_path] = _file_metadata(path)

    report: ExportReport = {
        "schema_version": 1,
        "seed": seed,
        "counts": counts,
        "files": files,
    }
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def validate_export(output_dir: Path) -> ValidationReport:
    """Fail closed on checksum, schema, count, ID, or split-family violations."""
    errors: list[str] = []
    try:
        raw_report = json.loads((output_dir / "dataset_manifest.json").read_text())
        report = cast(ExportReport, raw_report)
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        return {"status": "blocked", "errors": [f"invalid dataset manifest: {exc}"]}

    manifests: dict[Split, list[ExampleManifest]] = {}
    for relative_path, expected in report["files"].items():
        path = output_dir / relative_path
        if not path.is_file():
            errors.append(f"missing file: {relative_path}")
            continue
        actual = _file_metadata(path)
        if actual["sha256"] != expected["sha256"]:
            errors.append(f"checksum mismatch: {relative_path}")

    for split in _SPLITS:
        sft_records = _parse_jsonl(
            output_dir / "sft" / f"{split}.jsonl", SftRecord, errors
        )
        split_manifests = _parse_jsonl(
            output_dir / "manifests" / f"{split}.jsonl", ExampleManifest, errors
        )
        manifests[split] = split_manifests
        expected_count = report["counts"][split]
        if len(sft_records) != expected_count or len(split_manifests) != expected_count:
            errors.append(f"count mismatch: {split}")

    ids = [item.example_id for split_items in manifests.values() for item in split_items]
    if len(ids) != len(set(ids)):
        errors.append("duplicate example IDs across dataset")

    families = {
        split: {item.scenario_family for item in split_items}
        for split, split_items in manifests.items()
    }
    for left_index, left in enumerate(_SPLITS):
        for right in _SPLITS[left_index + 1 :]:
            if families[left].intersection(families[right]):
                errors.append(f"scenario-family leakage: {left} and {right}")

    return {"status": "blocked" if errors else "passed", "errors": errors}


def _parse_jsonl(
    path: Path, model: type[ModelT], errors: list[str]
) -> list[ModelT]:
    parsed: list[ModelT] = []
    if not path.is_file():
        return parsed
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            parsed.append(model.model_validate_json(line))
        except ValidationError as exc:
            errors.append(f"schema error: {path.name}:{line_number}: {exc.title}")
    return parsed


def _file_metadata(path: Path) -> FileMetadata:
    payload = path.read_bytes()
    return {"sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}
