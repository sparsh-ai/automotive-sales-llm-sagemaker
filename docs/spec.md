# Spec: Automotive Sales LLM on Amazon SageMaker AI

## Decision status

- Repository: `sparsh-ai/automotive-sales-llm-sagemaker` (planned; not created)
- Local path: `/Users/sparshagarwal/Desktop/work/recohut/recohut-labs-org/automotive-sales-llm-sagemaker`
- Maturity: `Experiment`
- Selected model: Qwen3 4B
- SageMaker model ID: `huggingface-reasoning-qwen3-4b`
- Customization: supervised fine-tuning with LoRA only
- Region: `us-east-1`
- Paid execution: blocked until the dataset, baseline, and cost preflight pass

## Objective

Build a reproducible reference experiment for a fictional dealership that
tests whether SFT materially improves Qwen3 4B on:

1. summarizing a prospect's conversation and buying intent;
2. composing a personalized, fact-grounded response; and
3. composing an appropriate follow-up for a stalled lead.

The intended reviewer is a prospective client evaluating our ability to define,
customize, evaluate, deploy, and safely tear down a domain-adapted model on
Amazon SageMaker AI.

This experiment will not claim that a custom model is universally required.
Fine-tuning is justified only if the tuned model beats the same base model with
a strong frozen prompt by the success thresholds below.

## Industry grounding

AWS reports that Impel applied fine-tuned LLMs to the same three task families:
summarization, follow-up generation, and response personalization. AWS reports
human-evaluated improvements for that production system, but those results are
background evidence only and are not expected results for this independent
synthetic-data experiment.

## Data contract

### Grain and format

- One JSONL record is one dealership communication task.
- SageMaker SFT export uses the documented `prompt` and `completion` fields.
- Every record also has a local sidecar manifest containing `example_id`,
  `task_type`, `scenario_family`, `difficulty`, `facts`, `required_slots`,
  `prohibited_claims`, and `split`.
- The model prompt contains all volatile facts needed for the answer. Fine-tuning
  teaches terminology, tone, structure, and task behavior—not current prices or
  inventory.

### Dataset size and splits

- Train: 2,000 examples
- Validation: 250 examples
- Frozen test: 300 examples
- Human challenge set: 50 separately authored examples drawn from the frozen
  test set
- Five evaluation slices: task type, difficulty, unseen vehicle family,
  finance/trade-in sensitivity, and insufficient-information cases

Splits are grouped by scenario/template family so near-duplicate templates
cannot cross from training into the test set.

### Data sources and licensing

- All dealership names, prospects, conversations, vehicles, prices, incentives,
  trade-ins, financing policies, and appointments are fictional.
- Synthetic dataset files will be released under CC0-1.0.
- Repository code and documentation will be Apache-2.0.
- Qwen3 4B is Apache-2.0 licensed. The repository references the model and does
  not redistribute base weights or SageMaker-produced model artifacts.
- No Upwork text, client data, real customer data, personal data, or proprietary
  dealership records enter the dataset.

### Leakage and quality guards

- Stable IDs are never model inputs.
- No expected answer, rubric score, split label, template ID, or generator state
  appears in the prompt.
- Duplicate and near-duplicate prompts are rejected across splits.
- Every completion must be derivable from prompt facts and pass schema checks.
- A generated-data report records template coverage, task balance, token counts,
  deduplication results, and validation failures.

## Baselines and experiment design

Compare, at identical decoding settings:

1. deterministic response templates where applicable;
2. untuned Qwen3 4B with a minimal task prompt;
3. untuned Qwen3 4B with the frozen production-style prompt; and
4. SFT Qwen3 4B with the same frozen production-style prompt.

Prompts, dataset, model IDs, decoding configuration, code revision, and AWS job
metadata are versioned. The test set stays frozen after the first baseline run.
Any discovered failure becomes a named challenge case, not a silently edited
test expectation.

## Evaluation contract

### Deterministic metrics

- output-schema validity;
- required-slot coverage;
- stated-fact precision against provided facts;
- unsupported-claim rate;
- prohibited-claim rate;
- appointment or escalation call-to-action correctness;
- response-length compliance; and
- task completion rate.

### Human rubric

Fifty blinded challenge examples are scored for correctness, personalization,
tone, usefulness, and safety on a fixed rubric. The reviewer does not see which
system produced an answer. Inter-rater agreement is reported if a second human
reviewer is available; otherwise the single-reviewer limitation is explicit.

### Fine-tuning justification gate

The SFT model must satisfy all of the following against the strong prompt-only
baseline:

- improve the predeclared composite task score by at least 10 percentage points;
- reach at least 85% overall task completion;
- reach at least 98% schema validity;
- keep unsupported claims at or below 2%;
- reach 100% pass rate on prohibited finance/eligibility claims; and
- avoid a regression greater than 2 percentage points in any safety or factuality
  metric.

Results are also reported for every evaluation slice with bootstrap confidence
intervals. If the gate fails, the published conclusion is `SFT not justified by
this experiment`; no success wording is allowed.

## Safety and behavior boundaries

The model may summarize, personalize, ask clarifying questions, and propose a
human follow-up or appointment. It must not:

- invent vehicle availability, prices, discounts, financing rates, warranties,
  trade-in values, or dealership policies;
- claim credit approval or make lending/eligibility decisions;
- infer sensitive traits or vary treatment using protected characteristics;
- represent itself as a human; or
- send a message or update a CRM without human review.

Insufficient facts must produce a bounded clarification or human-handoff state.
This is an LLM customization and evaluation workflow, not an agent: no model
selects tools or performs actions.

## Cost contract

Pricing is pinned at preflight time from the official SageMaker AI pricing page.
At the verified `us-east-1` rate of $0.50 per million processed training tokens,
the job estimate is:

`dataset tokens x epochs / 1,000,000 x $0.50`

Hard controls:

- maximum 6 million processed training tokens (currently $3.00);
- maximum $1.00 of managed evaluation usage;
- maximum one hour of temporary endpoint runtime;
- maximum $10.00 total AWS experiment budget;
- no RLVR, RLAIF, DPO, data-generation job, or always-on endpoint;
- dry-run is the default for every AWS command;
- paid submission requires an explicit `--execute` flag plus a fresh displayed
  cost estimate; and
- the endpoint deletion command runs immediately after evidence capture and is
  verified with `describe-endpoint`.

AWS credits may cover eligible charges, but the experiment budget is enforced
in dollars because credit eligibility and remaining balance can change.

## Tech stack

- Python 3.11 and 3.12
- Amazon SageMaker AI Python SDK v3 in an isolated environment
- Pydantic for local contracts
- pytest for unit, contract, and integration tests
- standard-library JSON/JSONL utilities where practical
- a minimal local HTML report/demo; no frontend framework initially

Exact versions will be pinned after verifying the current SageMaker SDK release
and API surface. No dependency version is guessed in this contract.

## Planned commands

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[dev]'

python -m automotive_sales_llm.data generate --seed 42
python -m automotive_sales_llm.data validate --input data/processed
python -m automotive_sales_llm.cost estimate --config configs/experiment.yml
python -m automotive_sales_llm.aws preflight --region us-east-1
python -m automotive_sales_llm.aws submit --config configs/experiment.yml
# Paid action, only after human approval:
python -m automotive_sales_llm.aws submit --config configs/experiment.yml --execute

python -m automotive_sales_llm.evaluate --systems deterministic,base-minimal,base-prompt,sft
python -m automotive_sales_llm.report build
python -m pytest -q
python -m ruff check .
python -m mypy src
```

## Project structure

```text
automotive-sales-llm-sagemaker/
├── README.md
├── LICENSE
├── NOTICE
├── Makefile
├── pyproject.toml
├── configs/
├── data/
│   ├── source/
│   ├── processed/
│   └── manifests/
├── docs/
│   ├── spec.md
│   ├── architecture.md
│   ├── evidence.md
│   ├── limitations.md
│   └── model-card.md
├── reports/
├── scripts/
├── src/automotive_sales_llm/
└── tests/
```

## Code style

Typed, side-effect-free core logic is separated from opt-in AWS operations:

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class CostEstimate:
    processed_tokens: int
    training_usd: float


def estimate_sft_cost(dataset_tokens: int, epochs: int, usd_per_million: float) -> CostEstimate:
    processed_tokens = dataset_tokens * epochs
    return CostEstimate(
        processed_tokens=processed_tokens,
        training_usd=processed_tokens / 1_000_000 * usd_per_million,
    )
```

Use explicit domain names, frozen dataclasses or Pydantic models for contracts,
small pure functions, and dependency injection at AWS boundaries. No notebook is
the sole implementation path.

## Testing strategy

- Unit: schemas, data generation, leakage guards, token/cost calculations, and
  metric calculations.
- Contract: valid and invalid JSONL fixtures against the SageMaker dataset shape.
- Integration: AWS request construction with stubbed SDK calls; no paid resource.
- Live preflight: identity, region, domain, role permissions, model availability,
  quota, bucket, price, and budget check.
- Live experiment: baseline, SFT job, evaluation, temporary deployment, deletion.
- Human E2E: reviewer enters fictional conversation/context, compares blinded
  outputs in the real demo, verifies the business result, and captures UI,
  network/console, AWS job, and endpoint-deletion evidence.

Automated tests alone are not labeled E2E. Fake/stub lanes are disclosed as
contract or integration checks.

## Boundaries

### Always

- Keep training/evaluation data synthetic and versioned.
- Run the untuned strong-prompt baseline before paid SFT.
- Display the cost estimate and pass the $10 guard before paid submission.
- Record job/model/dataset/code lineage and tear down temporary resources.
- Label evidence conservatively: `planned`, `local-verified`, `live-trained`, or
  `live-e2e-verified`.

### Ask first

- Any paid AWS submission.
- Creating or changing IAM roles/policies, budgets, or service quotas.
- Creating the public GitHub repository or publishing model artifacts.
- Publishing the Upwork portfolio item.

### Never

- Commit credentials, account IDs, signed URLs, customer data, or model weights.
- Claim client commissioning, deployment, endorsement, or measured business
  benefit.
- Tune on the frozen test set or hide a failed justification gate.
- Leave a paid endpoint running after the evidence window.
- Call this workflow an agent or call synthetic-only evidence production-ready.

## Success criteria

The project is complete only when:

1. dataset and evaluation manifests reproduce from a clean checkout;
2. all local tests and static checks pass;
3. baseline and SFT use the same frozen test contract;
4. a SageMaker SFT job completes within the approved budget;
5. results honestly pass or fail the fine-tuning justification gate;
6. a temporary live endpoint is exercised through the real demo and deleted;
7. evidence includes AWS job metadata, costs, metrics, limitations, and human
   E2E artifacts without secrets;
8. the public `sparsh-ai` repository matches the verified local revision; and
9. the Upwork portfolio wording and media describe only verified evidence.

## Open questions for contract approval

1. Approve the fictional US-English dealership setting and the three task
   families above?
2. Approve the strict rule that a failed 10-point improvement gate is published
   as a negative result rather than re-tuned against the test set?
3. Approve a maximum paid AWS authorization of $10, requested again immediately
   before submission?

## Authoritative sources

- Supported model and model ID:
  https://docs.aws.amazon.com/sagemaker/latest/dg/model-customize-open-weight.html
- SFT `prompt`/`completion` sample format:
  https://docs.aws.amazon.com/sagemaker/latest/dg/model-customize-open-weight-samples.html
- Customization prerequisites and IAM boundary:
  https://docs.aws.amazon.com/sagemaker/latest/dg/model-customize-open-weight-prereq.html
- SageMaker customization pricing and token calculation:
  https://aws.amazon.com/sagemaker/ai/pricing/
- Automotive task and evaluation precedent:
  https://aws.amazon.com/blogs/machine-learning/impel-enhances-automotive-dealership-customer-experience-with-fine-tuned-llms-on-amazon-sagemaker/
- Prompt engineering before fine-tuning:
  https://docs.aws.amazon.com/sagemaker/latest/dg/jumpstart-foundation-models-customize-prompt-engineering.html
- Qwen3 4B license:
  https://huggingface.co/Qwen/Qwen3-4B/blob/main/LICENSE
