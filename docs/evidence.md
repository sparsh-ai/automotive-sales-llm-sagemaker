# Evidence ledger

Evidence labels are deliberately conservative.

| Evidence | State | Verification |
| --- | --- | --- |
| Experiment specification | verified locally | human-approved `docs/spec.md` |
| Synthetic dataset | verified locally | 2,000 train, 250 validation, 300 test |
| Dataset integrity | verified locally | SHA-256 manifest and split-family validator |
| Exact training token count | verified locally | 581,639 Qwen3 tokens |
| Estimated three-epoch SFT cost | verified locally | 1,744,917 processed tokens, about $0.87 |
| Evaluation implementation | verified locally | deterministic grounding, schema, task, and safety tests |
| Portfolio demo | browser-verified locally | desktop/mobile rendering, controls, accessibility tree, clean console |
| Untuned baseline | verified live on AWS | 300/300 frozen predictions; composite 6.40%; schema validity 9.67% |
| Baseline teardown | verified live on AWS | zero remaining endpoint, endpoint-config, and model resources |
| SFT job | blocked before billing | account quota was 0; increase to 1 requested July 11, 2026 |
| Tuned evaluation | pending live AWS run | same 300 examples and frozen scorer required |
| Human E2E | pending live AWS run | browser, endpoint, business outcome, and teardown proof required |

## Current local verification commands

```bash
python -m ruff check src tests
python -m mypy src
python -m pytest -q
python -m automotive_sales_llm.data validate --input data/processed
python -m build
```

Passing these checks proves local mechanics; it does not prove live training quality or
real-world business value.

## Live baseline evidence

- Model: Qwen3 4B via SageMaker JumpStart, Hub content version `1.37.0`
- Instance: one temporary `ml.g5.xlarge`
- Frozen test examples: 300
- Successful live inference runtime after deployment: 1,546 seconds
- Prediction file: retained privately because it contains full synthetic prompts and raw outputs
- Aggregate report: retained privately until the tuned comparison is complete
- Teardown: endpoint deletion verified; endpoint configuration and model list counts returned zero

Two pre-billing failures were preserved during the live lane: the account initially had zero
`ml.g5.2xlarge` endpoint quota, and the first successful endpoint returned a newer response envelope
than the local normalizer accepted. The final baseline used the quota-positive `ml.g5.xlarge`, and
the response normalizer now has regression tests for DJL and OpenAI-compatible envelopes.

The SFT submission then stopped before job creation because the account's serverless model
customization quota was zero. A request for the minimum quota of one concurrent job is pending.
