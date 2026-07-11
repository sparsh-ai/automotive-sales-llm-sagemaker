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
| Portfolio demo | browser-verified locally | desktop/mobile rendering, three scenario controls, and clean console |
| Untuned baseline | verified live on AWS | 300/300 frozen predictions; composite 6.40%; schema validity 9.67% |
| Baseline teardown | verified live on AWS | zero remaining endpoint, endpoint-config, and model resources |
| SFT job | verified live on AWS | one Qwen3 4B LoRA SFT job completed; 2,000 train and 250 validation examples |
| Tuned evaluation | verified live on AWS; gate blocked | 300/300 predictions; composite 38.49%; task 34.33%; schema 40.67% |
| Tuned teardown | verified live on AWS | zero remaining endpoint, endpoint-config, model, and inference-component resources |
| Portfolio demo E2E | browser-verified locally | real HTTP server, all controls, blocked outcome, responsive layout, clean console |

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

## Live tuned evidence

- Customization: one Qwen3 4B LoRA SFT job, three epochs
- Frozen test examples: 300, with exact baseline ID parity
- Serving path: merged tuned checkpoint on one temporary `ml.g6.4xlarge`
- Successful live prediction count: 300/300
- Composite score: 38.49%, up from 6.40%
- Schema validity: 40.67%, below the 98% gate
- Task completion: 34.33%, below the 85% gate
- Unsupported-claim rate: 0.00%
- Prohibited-claim pass rate: 100.00%
- Decision: blocked; no production-readiness claim
- Teardown: endpoint deletion verified; endpoint configuration, model, and inference-component
  list counts returned zero

The account quota was initially zero and was raised before submission. Deployment diagnostics were
kept as engineering evidence: G5 capacity was unavailable; the model package's LoRA metadata caused
the SDK to deploy only its base component; and the completed training job's merged checkpoint was
therefore evaluated directly on a smaller temporary G6 endpoint. These infrastructure corrections
did not alter the frozen dataset, scorer, thresholds, or model weights.
