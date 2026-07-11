import pytest

from automotive_sales_llm.cost import BudgetExceeded, estimate_sft_cost


def test_estimate_sft_cost_multiplies_dataset_tokens_by_epochs() -> None:
    estimate = estimate_sft_cost(
        dataset_tokens=1_500_000,
        epochs=3,
        usd_per_million_tokens=0.50,
        budget_usd=10.00,
    )

    assert estimate.processed_tokens == 4_500_000
    assert estimate.training_usd == pytest.approx(2.25)
    assert estimate.remaining_budget_usd == pytest.approx(7.75)


def test_estimate_sft_cost_rejects_jobs_over_budget() -> None:
    with pytest.raises(BudgetExceeded, match="exceeds the configured budget"):
        estimate_sft_cost(
            dataset_tokens=8_000_000,
            epochs=3,
            usd_per_million_tokens=0.50,
            budget_usd=10.00,
        )


@pytest.mark.parametrize(
    "dataset_tokens,epochs,rate,budget",
    [(0, 3, 0.5, 10), (10, 0, 0.5, 10), (10, 3, 0, 10), (10, 3, 0.5, 0)],
)
def test_estimate_sft_cost_rejects_non_positive_inputs(
    dataset_tokens: int, epochs: int, rate: float, budget: float
) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        estimate_sft_cost(
            dataset_tokens=dataset_tokens,
            epochs=epochs,
            usd_per_million_tokens=rate,
            budget_usd=budget,
        )
