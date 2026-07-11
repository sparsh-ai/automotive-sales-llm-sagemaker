# Architecture

This repository separates deterministic experiment controls from paid AWS operations.

```mermaid
flowchart LR
    G["Deterministic synthetic generator"] --> V["Schema, leakage, and checksum validation"]
    V --> D["Versioned prompt/completion JSONL"]
    D --> B["Untuned Qwen3 4B baseline"]
    D --> S["SageMaker LoRA SFT"]
    B --> E["Frozen 300-example evaluation"]
    S --> T["Temporary tuned endpoint"]
    T --> E
    E --> R["Grounding, format, safety, and task metrics"]
    R --> J{"10-point justification gate"}
    J -->|Pass| P["SFT justified for this experiment"]
    J -->|Fail| N["Publish negative result"]
    B --> X["Delete temporary endpoint"]
    T --> X
```

## Boundaries

- `dataset.py`, `contracts.py`, `export.py`, `tokens.py`, and `evaluation.py` are pure or
  local-first experiment logic.
- `aws_plan.py` refuses paid execution unless the exact displayed estimate is confirmed.
- `aws_gateway.py` is the only SageMaker SFT submission boundary.
- `inference.py` normalizes the AWS-documented Qwen endpoint response without retaining
  hidden reasoning.
- `demo/` is a static evidence viewer. It cannot send messages, mutate a CRM, or invoke an
  endpoint.

This is an LLM customization workflow, not an agent. No model selects tools or actions.
