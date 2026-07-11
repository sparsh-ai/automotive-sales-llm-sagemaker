from automotive_sales_llm.aws_plan import ExperimentConfig, build_submission_plan, submit_sft


class FakeGateway:
    def __init__(self) -> None:
        self.submitted = False

    def submit(self, plan: object) -> str:
        del plan
        self.submitted = True
        return "automotive-qwen3-sft-test"


def _config() -> ExperimentConfig:
    return ExperimentConfig(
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


def test_build_submission_plan_applies_exact_token_cost_guard() -> None:
    plan = build_submission_plan(config=_config(), training_tokens=581_639)

    assert plan.processed_tokens == 1_744_917
    assert plan.estimated_training_usd == 0.8724585
    assert plan.training_type == "LORA"


def test_submit_sft_defaults_to_dry_run_without_calling_gateway() -> None:
    gateway = FakeGateway()
    plan = build_submission_plan(config=_config(), training_tokens=581_639)

    result = submit_sft(plan=plan, gateway=gateway, execute=False, confirmed_cost_usd=None)

    assert result["status"] == "dry-run"
    assert gateway.submitted is False


def test_submit_sft_requires_exact_cost_confirmation() -> None:
    gateway = FakeGateway()
    plan = build_submission_plan(config=_config(), training_tokens=581_639)

    result = submit_sft(plan=plan, gateway=gateway, execute=True, confirmed_cost_usd=0.87)

    assert result["status"] == "blocked"
    assert gateway.submitted is False


def test_submit_sft_calls_gateway_after_exact_confirmation() -> None:
    gateway = FakeGateway()
    plan = build_submission_plan(config=_config(), training_tokens=581_639)

    result = submit_sft(
        plan=plan,
        gateway=gateway,
        execute=True,
        confirmed_cost_usd=plan.estimated_training_usd,
    )

    assert result == {"status": "submitted", "job_name": "automotive-qwen3-sft-test"}
    assert gateway.submitted is True
