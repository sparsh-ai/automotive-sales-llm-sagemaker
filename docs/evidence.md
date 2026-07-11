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
| Untuned baseline | pending live AWS run | 300 frozen endpoint predictions required |
| SFT job | pending paid AWS run | SageMaker job metadata and output model package required |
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
