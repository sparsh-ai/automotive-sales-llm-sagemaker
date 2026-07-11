"""Safe, testable plan for an opt-in SageMaker SFT submission."""

from typing import Literal, Protocol, TypedDict

from pydantic import BaseModel, ConfigDict, Field

from automotive_sales_llm.cost import estimate_sft_cost


class ExperimentConfig(BaseModel):
    """Immutable cloud configuration for the single approved experiment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: Literal["huggingface-reasoning-qwen3-4b"]
    region: Literal["us-east-1"]
    epochs: int = Field(gt=0)
    training_price_usd_per_million: float = Field(gt=0)
    total_budget_usd: float = Field(gt=0, le=10)
    model_package_group: str = Field(min_length=1)
    training_s3_uri: str = Field(pattern=r"^s3://")
    validation_s3_uri: str = Field(pattern=r"^s3://")
    output_s3_uri: str = Field(pattern=r"^s3://")
    role_arn: str = Field(pattern=r"^arn:aws:iam::[0-9]{12}:role/")


class SubmissionPlan(BaseModel):
    """Fully resolved dry-run plan shown before any paid call."""

    model_config = ConfigDict(frozen=True)

    model_id: str
    region: str
    training_type: Literal["LORA"]
    model_package_group: str
    training_s3_uri: str
    validation_s3_uri: str
    output_s3_uri: str
    role_arn: str
    epochs: int
    training_tokens: int
    processed_tokens: int
    estimated_training_usd: float
    total_budget_usd: float


class SubmissionResult(TypedDict, total=False):
    status: str
    job_name: str
    reason: str


class TrainingGateway(Protocol):
    """Boundary around the paid SageMaker SDK operation."""

    def submit(self, plan: SubmissionPlan) -> str: ...


def build_submission_plan(
    *, config: ExperimentConfig, training_tokens: int
) -> SubmissionPlan:
    """Resolve token pricing and fail before producing an over-budget plan."""
    estimate = estimate_sft_cost(
        dataset_tokens=training_tokens,
        epochs=config.epochs,
        usd_per_million_tokens=config.training_price_usd_per_million,
        budget_usd=config.total_budget_usd,
    )
    return SubmissionPlan(
        model_id=config.model_id,
        region=config.region,
        training_type="LORA",
        model_package_group=config.model_package_group,
        training_s3_uri=config.training_s3_uri,
        validation_s3_uri=config.validation_s3_uri,
        output_s3_uri=config.output_s3_uri,
        role_arn=config.role_arn,
        epochs=config.epochs,
        training_tokens=training_tokens,
        processed_tokens=estimate.processed_tokens,
        estimated_training_usd=estimate.training_usd,
        total_budget_usd=config.total_budget_usd,
    )


def submit_sft(
    *,
    plan: SubmissionPlan,
    gateway: TrainingGateway,
    execute: bool,
    confirmed_cost_usd: float | None,
) -> SubmissionResult:
    """Default to dry-run and require the exact displayed estimate for execution."""
    if not execute:
        return {"status": "dry-run"}
    if confirmed_cost_usd is None or abs(confirmed_cost_usd - plan.estimated_training_usd) > 1e-9:
        return {
            "status": "blocked",
            "reason": "confirmed cost must exactly match the displayed estimate",
        }
    return {"status": "submitted", "job_name": gateway.submit(plan)}
