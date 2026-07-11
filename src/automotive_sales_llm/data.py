"""Command-line interface for dataset generation and validation."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from automotive_sales_llm.dataset import DatasetCounts, generate_dataset
from automotive_sales_llm.export import validate_export, write_dataset


def main(argv: Sequence[str] | None = None) -> int:
    """Generate or validate the versioned synthetic dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate")
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    generate.add_argument("--train-count", type=int, default=2000)
    generate.add_argument("--validation-count", type=int, default=250)
    generate.add_argument("--test-count", type=int, default=300)

    validate = subparsers.add_parser("validate")
    validate.add_argument("--input", type=Path, default=Path("data/processed"))

    args = parser.parse_args(argv)
    if args.command == "generate":
        counts = DatasetCounts(
            train=args.train_count,
            validation=args.validation_count,
            test=args.test_count,
        )
        dataset = generate_dataset(seed=args.seed, counts=counts)
        generation_report = write_dataset(
            dataset=dataset, output_dir=args.output_dir, seed=args.seed
        )
        print(json.dumps(generation_report, indent=2, sort_keys=True))
        return 0

    validation_report = validate_export(args.input)
    print(json.dumps(validation_report, indent=2, sort_keys=True))
    return 0 if validation_report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
