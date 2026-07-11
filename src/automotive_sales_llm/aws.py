"""Read-only AWS preflight command."""

import argparse
import json
from collections.abc import Sequence
from importlib import import_module
from pathlib import Path
from typing import cast

from automotive_sales_llm.aws_gateway import SageMakerTrainingGateway
from automotive_sales_llm.aws_plan import (
    ExperimentConfig,
    TrainingGateway,
    build_submission_plan,
    submit_sft,
)
from automotive_sales_llm.aws_preflight import AwsClients, assess_preflight, default_clients
from automotive_sales_llm.tokens import Tokenizer, count_sft_tokens


def main(
    argv: Sequence[str] | None = None,
    *,
    clients: AwsClients | None = None,
    gateway: TrainingGateway | None = None,
    training_tokens: int | None = None,
) -> int:
    """Run preflight or produce a confirmation-gated SFT submission."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    preflight = subparsers.add_parser("preflight")
    preflight.add_argument("--region", default="us-east-1", choices=["us-east-1"])
    submit = subparsers.add_parser("submit")
    submit.add_argument("--config", type=Path, required=True)
    submit.add_argument(
        "--training-data", type=Path, default=Path("data/processed/sft/train.jsonl")
    )
    submit.add_argument("--execute", action="store_true")
    submit.add_argument("--confirm-cost-usd", type=float)
    args = parser.parse_args(argv)

    if args.command == "preflight":
        selected_clients = clients or default_clients(args.region)
        report = assess_preflight(selected_clients)
        print(json.dumps(report.model_dump(), indent=2, sort_keys=True))
        return 0 if report.status == "ready" else 1

    config = ExperimentConfig.model_validate_json(args.config.read_text(encoding="utf-8"))
    selected_clients = clients or default_clients(config.region)
    report = assess_preflight(selected_clients)
    if args.execute and report.status != "ready":
        print(json.dumps(report.model_dump(), indent=2, sort_keys=True))
        return 1

    token_count = training_tokens or _count_qwen_tokens(args.training_data)
    plan = build_submission_plan(config=config, training_tokens=token_count)
    result = submit_sft(
        plan=plan,
        gateway=gateway or SageMakerTrainingGateway(),
        execute=args.execute,
        confirmed_cost_usd=args.confirm_cost_usd,
    )
    output = {
        "preflight": report.model_dump(),
        "plan": {
            "model_id": plan.model_id,
            "region": plan.region,
            "training_type": plan.training_type,
            "epochs": plan.epochs,
            "training_tokens": plan.training_tokens,
            "processed_tokens": plan.processed_tokens,
            "estimated_training_usd": plan.estimated_training_usd,
            "total_budget_usd": plan.total_budget_usd,
        },
        "result": result,
    }
    print(json.dumps(output, indent=2, sort_keys=True))
    return 1 if result["status"] == "blocked" else 0


def _count_qwen_tokens(training_data: Path) -> int:
    transformers = import_module("transformers")
    auto_tokenizer = transformers.AutoTokenizer
    tokenizer = auto_tokenizer.from_pretrained("Qwen/Qwen3-4B")
    return count_sft_tokens(training_data, cast(Tokenizer, tokenizer))


if __name__ == "__main__":
    raise SystemExit(main())
