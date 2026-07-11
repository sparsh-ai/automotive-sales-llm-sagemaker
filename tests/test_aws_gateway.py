from types import SimpleNamespace
from typing import Any

from automotive_sales_llm.aws_gateway import SageMakerTrainingGateway
from automotive_sales_llm.aws_plan import ExperimentConfig, build_submission_plan


class FakeTrainer:
    def __init__(self) -> None:
        self.hyperparameters = SimpleNamespace(max_epochs=None)
        self.wait: bool | None = None

    def train(self, *, wait: bool) -> object:
        self.wait = wait
        return SimpleNamespace(training_job_name="automotive-qwen3-sft-20260711")


def test_gateway_constructs_lora_trainer_and_submits_non_blocking() -> None:
    captured: dict[str, Any] = {}
    trainer = FakeTrainer()

    def factory(**kwargs: Any) -> FakeTrainer:
        captured.update(kwargs)
        return trainer

    config = ExperimentConfig(
        model_id="huggingface-reasoning-qwen3-4b",
        region="us-east-1",
        epochs=3,
        training_price_usd_per_million=0.50,
        total_budget_usd=10.00,
        model_package_group="automotive-sales-qwen3",
        training_s3_uri="s3://example/train.jsonl",
        validation_s3_uri="s3://example/validation.jsonl",
        output_s3_uri="s3://example/output/",
        role_arn="arn:aws:iam::111122223333:role/SageMakerExecution",
    )
    plan = build_submission_plan(config=config, training_tokens=581_639)

    job_name = SageMakerTrainingGateway(trainer_factory=factory).submit(plan)

    assert job_name == "automotive-qwen3-sft-20260711"
    assert captured["model"] == "huggingface-reasoning-qwen3-4b"
    assert captured["training_type"] == "LORA"
    assert captured["training_dataset"] == "s3://example/train.jsonl"
    assert captured["role"] == "arn:aws:iam::111122223333:role/SageMakerExecution"
    assert trainer.hyperparameters.max_epochs == 3
    assert trainer.wait is False
