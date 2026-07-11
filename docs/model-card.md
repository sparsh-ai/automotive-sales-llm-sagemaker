# Model card: Automotive Sales Qwen3 4B SFT candidate

## Status

`planned-live-training` — no customized model artifact exists yet.

## Base model

- Model: Qwen3 4B
- SageMaker Hub ID: `huggingface-reasoning-qwen3-4b`
- Base-model license: Apache-2.0
- Customization: LoRA supervised fine-tuning only

## Intended use

Drafting human-reviewed summaries, personalized replies, and follow-ups from explicitly provided
fictional dealership facts. The candidate should learn task structure, automotive terminology,
and bounded response behavior rather than memorize volatile inventory.

## Out of scope

- Autonomous sending or CRM updates
- Credit, lending, eligibility, trade-in, or pricing decisions
- Inventory or discount promises
- Real customer data
- Safety-critical vehicle guidance
- Production deployment claims

## Training data

2,000 synthetic examples with 250 validation examples. Scenario families do not cross splits.
The dataset is CC0-1.0 and contains no Upwork or client text.

## Evaluation

The frozen 300-example test measures JSON validity, task completion, required-slot coverage,
unsupported claims, prohibited finance claims, and factual precision. Fine-tuning is justified
only if it clears every threshold in `docs/spec.md`.

## Known risks

Synthetic-template alignment, incomplete semantic hallucination detection, domain shift, and
single-reviewer subjectivity. See `docs/limitations.md`.
