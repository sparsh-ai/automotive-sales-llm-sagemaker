from pathlib import Path

from automotive_sales_llm.tokens import count_sft_tokens


class WhitespaceTokenizer:
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return list(range(len(text.split())))


def test_count_sft_tokens_counts_prompt_and_completion_tokens(tmp_path: Path) -> None:
    data = (
        '{"prompt":"one two","completion":"three four five"}\n'
        '{"prompt":"six","completion":"seven eight"}\n'
    )
    dataset_path = tmp_path / "train.jsonl"
    dataset_path.write_text(data)

    count = count_sft_tokens(dataset_path, WhitespaceTokenizer())

    assert count == 8
