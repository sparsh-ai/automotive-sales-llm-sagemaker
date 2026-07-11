"""Deterministic cost guardrails for SageMaker model customization."""

from dataclasses import dataclass


class BudgetExceeded(ValueError):
    """Raised when an estimated paid operation exceeds its configured budget."""


@dataclass(frozen=True)
class CostEstimate:
    """Token and dollar estimate for one SFT customization job."""

    processed_tokens: int
    training_usd: float
    remaining_budget_usd: float


def estimate_sft_cost(
    *,
    dataset_tokens: int,
    epochs: int,
    usd_per_million_tokens: float,
    budget_usd: float,
) -> CostEstimate:
    """Estimate SFT cost and fail closed when the configured budget is exceeded."""
    values = (dataset_tokens, epochs, usd_per_million_tokens, budget_usd)
    if any(value <= 0 for value in values):
        raise ValueError("Cost estimate inputs must be positive")

    processed_tokens = dataset_tokens * epochs
    training_usd = processed_tokens / 1_000_000 * usd_per_million_tokens
    if training_usd > budget_usd:
        raise BudgetExceeded(
            f"Estimated training cost ${training_usd:.2f} exceeds the configured budget "
            f"of ${budget_usd:.2f}"
        )

    return CostEstimate(
        processed_tokens=processed_tokens,
        training_usd=training_usd,
        remaining_budget_usd=budget_usd - training_usd,
    )
