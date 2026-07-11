from pathlib import Path

from automotive_sales_llm.data import main


def test_data_cli_generates_and_validates_a_dataset(tmp_path: Path) -> None:
    generated = main(
        [
            "generate",
            "--seed",
            "42",
            "--output-dir",
            str(tmp_path),
            "--train-count",
            "9",
            "--validation-count",
            "6",
            "--test-count",
            "6",
        ]
    )
    validated = main(["validate", "--input", str(tmp_path)])

    assert generated == 0
    assert validated == 0
