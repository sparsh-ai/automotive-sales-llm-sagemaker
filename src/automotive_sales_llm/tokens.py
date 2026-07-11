"""Model-token accounting for SFT datasets."""

from pathlib import Path
from typing import Protocol

from automotive_sales_llm.contracts import SftRecord


class Tokenizer(Protocol):
    """Small tokenizer boundary used by the cost estimator."""

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]: ...


def count_sft_tokens(dataset_path: Path, tokenizer: Tokenizer) -> int:
    """Count prompt and completion tokens in a validated SFT JSONL file."""
    total = 0
    for line in dataset_path.read_text(encoding="utf-8").splitlines():
        record = SftRecord.model_validate_json(line)
        total += len(tokenizer.encode(record.prompt, add_special_tokens=False))
        total += len(tokenizer.encode(record.completion, add_special_tokens=False))
    return total
