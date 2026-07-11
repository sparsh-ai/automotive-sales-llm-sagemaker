# Synthetic dealership dataset

The files under `processed/` were generated deterministically with:

```bash
python -m automotive_sales_llm.data generate --seed 42 --output-dir data/processed
python -m automotive_sales_llm.data validate --input data/processed
```

They contain fictional dealerships, vehicles, prospects, conversations, prices,
policies, and outcomes. They contain no Upwork posting text, client data, real
customer data, or personal data.

- `processed/sft/*.jsonl` contains only SageMaker-facing `prompt` and
  `completion` records.
- `processed/manifests/*.jsonl` contains evaluation metadata that must never be
  passed to the model.
- `processed/dataset_manifest.json` pins counts and SHA-256 checksums.

The synthetic dataset is dedicated to the public domain under CC0-1.0:
https://creativecommons.org/publicdomain/zero/1.0/
