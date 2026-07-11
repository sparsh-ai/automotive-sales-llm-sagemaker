# Experiment configuration

Copy `experiment.example.json` to a file outside version control and replace the fictional account
number and S3 paths with preflight-approved resources. Never commit an account-specific config.

Dry-run:

```bash
python -m automotive_sales_llm.aws submit --config /secure/path/experiment.json
```

Paid submission remains blocked unless all AWS preflight checks pass and both flags are present:

```bash
python -m automotive_sales_llm.aws submit \
  --config /secure/path/experiment.json \
  --execute \
  --confirm-cost-usd 0.8724585
```

Refresh the displayed estimate immediately before execution. The value above is specific to the
current 581,639-token training dataset, three epochs, and the verified $0.50/M-token rate.
