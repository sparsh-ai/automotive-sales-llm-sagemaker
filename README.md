# Automotive Sales LLM on Amazon SageMaker AI

[![CI](https://github.com/sparsh-ai/automotive-sales-llm-sagemaker/actions/workflows/ci.yml/badge.svg)](https://github.com/sparsh-ai/automotive-sales-llm-sagemaker/actions/workflows/ci.yml)

A transparent reference experiment testing whether LoRA supervised fine-tuning of Qwen3 4B
materially improves dealership conversation summaries, personalized replies, and stalled-lead
follow-ups over a strong prompt-only baseline.

> **Current evidence:** local mechanics and browser demo verified; the 300-example live SageMaker
> prompt-only baseline and its endpoint teardown are verified. LoRA SFT is pending an AWS quota
> increase, so no tuned-model result is claimed. This repository does not claim a client
> deployment, endorsement, or production readiness.

## Why this project exists

AWS documents an automotive dealership use case where fine-tuned LLMs supported conversation
summarization, response personalization, and follow-up generation. This independent project
recreates that problem contract with fully synthetic data, a smaller open model, explicit cost
controls, and a predeclared failure condition.

Fine-tuning is considered justified only if it beats the frozen prompt-only baseline by at least
10 percentage points while meeting every factuality, format, and safety threshold. If it does not,
the project publishes a negative result.

## Experiment at a glance

| Item | Contract |
| --- | --- |
| Base model | Qwen3 4B |
| SageMaker model ID | `huggingface-reasoning-qwen3-4b` |
| Customization | LoRA SFT only |
| Training data | 2,000 synthetic examples |
| Validation data | 250 synthetic examples |
| Frozen test data | 300 split-isolated examples |
| Exact training tokens | 581,639 |
| Three-epoch processed tokens | 1,744,917 |
| Estimated SFT training charge | about $0.87 at $0.50/M tokens |
| Total AWS experiment ceiling | $10 |

## Live baseline result

The frozen prompt-only Qwen3 4B baseline completed on July 11, 2026 using a temporary
`ml.g5.xlarge` SageMaker endpoint. All 300 manifest IDs were scored, and the endpoint, endpoint
configuration, and model resource were deleted and verified afterward.

| Metric | Baseline |
| --- | ---: |
| Composite score | 6.40% |
| JSON schema validity | 9.67% |
| Task completion | 0.00% |
| Factual precision | 9.67% |
| Unsupported-claim rate | 0.00% |
| Prohibited-claim pass rate | 99.67% |

These weak results do not prove that fine-tuning will succeed. They establish the frozen baseline
that the tuned model must beat without relaxing any safety threshold.

The repository contains no model weights, Upwork posting text, client data, customer data, or real
personal information.

## What is implemented

- deterministic generation of fictional dealership conversations and facts;
- separate SageMaker `prompt`/`completion` records and evaluation-only manifests;
- checksum, schema, count, duplicate-ID, and split-family leakage validation;
- exact Qwen tokenizer accounting and fail-closed dollar budget checks;
- deterministic JSON, task, slot, factuality, unsupported-price, and finance-claim metrics;
- immutable fine-tuning justification thresholds;
- SageMaker Python SDK v3 LoRA SFT gateway, dry-run by default;
- Qwen endpoint response normalization without retaining hidden reasoning;
- responsive static comparison workbench with honest pending/live evidence states; and
- Python 3.11/3.12 CI for lint, types, tests, data integrity, package build, and audit.

This is an LLM customization workflow, not an agent. No model selects tools or performs actions.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[dev]'

python -m automotive_sales_llm.data validate --input data/processed
python -m pytest -q
python -m ruff check src tests
python -m mypy src
python -m build
```

Reproduce the dataset:

```bash
python -m automotive_sales_llm.data generate --seed 42 --output-dir data/processed
python -m automotive_sales_llm.data validate --input data/processed
```

View the local portfolio workbench:

```bash
make serve-demo
# open http://127.0.0.1:8765
```

Install the opt-in AWS dependencies only for cloud preflight and execution:

```bash
python -m pip install -e '.[aws,dev]'
```

No command submits a paid job by default. The execution boundary additionally requires an exact
displayed-cost confirmation.

## Evidence map

- [Experiment specification](docs/spec.md)
- [Architecture](docs/architecture.md)
- [Evidence ledger](docs/evidence.md)
- [Model card](docs/model-card.md)
- [Limitations](docs/limitations.md)
- [Security policy](SECURITY.md)
- [Synthetic dataset contract](data/README.md)
- [Portfolio workbench](demo/index.html)

## Safety boundary

Outputs are drafts for human review. The model must not approve credit, make lending or eligibility
decisions, promise inventory or discounts, infer protected traits, send messages, or update a CRM.
Missing facts must produce clarification or handoff behavior.

## Licensing

- Code and documentation: Apache-2.0, see [LICENSE](LICENSE).
- Synthetic dataset: CC0-1.0, see [data/README.md](data/README.md).
- Qwen3 4B: Apache-2.0. Model weights are referenced, not redistributed.

## Authoritative sources

- [SageMaker supported open-weight customization models](https://docs.aws.amazon.com/sagemaker/latest/dg/model-customize-open-weight.html)
- [SageMaker SFT sample dataset format](https://docs.aws.amazon.com/sagemaker/latest/dg/model-customize-open-weight-samples.html)
- [SageMaker customization pricing](https://aws.amazon.com/sagemaker/ai/pricing/)
- [AWS automotive fine-tuning customer solution](https://aws.amazon.com/blogs/machine-learning/impel-enhances-automotive-dealership-customer-experience-with-fine-tuned-llms-on-amazon-sagemaker/)
- [AWS Qwen3 SageMaker deployment example](https://aws.amazon.com/blogs/machine-learning/qwen3-family-of-reasoning-models-now-available-in-amazon-bedrock-marketplace-and-amazon-sagemaker-jumpstart/)
- [Qwen3 4B license](https://huggingface.co/Qwen/Qwen3-4B/blob/main/LICENSE)
