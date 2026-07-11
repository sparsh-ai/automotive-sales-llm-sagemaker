# Limitations

- All training and evaluation data is synthetic. Results cannot establish dealership revenue,
  conversion, customer-satisfaction, fairness, or operational impact.
- Template-generated completions can make format and terminology improvements easier than they
  would be on naturally occurring conversations.
- The 300-example test set covers selected fictional scenarios, not the full automotive retail
  distribution.
- Deterministic factuality checks detect unsupported prices and selected unsafe phrases, but they
  are not a complete semantic hallucination detector.
- A single human reviewer cannot establish reliable inter-rater agreement. Any one-reviewer
  rubric result will be labeled accordingly.
- AWS service availability, supported Hub versions, prices, quotas, and deployment instance
  recommendations can change. Preflight must refresh them immediately before a paid run.
- A successful SFT gate applies only to Qwen3 4B, this dataset revision, these prompts, and these
  metrics. It is not a general claim that fine-tuning is superior to prompting or RAG.
- The static demo is an evidence viewer, not a deployed dealership application.
- The evaluated SFT candidate failed its release gate: only 40.67% of outputs matched the JSON
  schema and 34.33% completed the requested task. Material improvement over a weak baseline does
  not make the candidate production-ready.
