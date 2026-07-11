# Automotive Sales LLM on Amazon SageMaker AI

Status: **Experiment contract — implementation not started**

This planned reference implementation will test whether supervised fine-tuning
of Qwen3 4B improves three fictional automotive-dealership communication tasks:

- conversation summarization;
- personalized prospect responses; and
- stalled-lead follow-up generation.

The project is inspired by recurring model-customization demand and published
AWS automotive examples. It is not commissioned, endorsed, or used by an
Upwork client. All dealership, vehicle, policy, and conversation data will be
synthetic.

Implementation is gated on approval of [the experiment specification](docs/spec.md).
No AWS training job or public GitHub repository has been created yet.

## Verified platform facts

- SageMaker AI lists Qwen3 4B as model ID
  `huggingface-reasoning-qwen3-4b` and supports LoRA SFT.
- AWS prices SFT by processed training tokens: dataset tokens multiplied by
  epochs. The current Qwen3 4B rate in `us-east-1` is recorded in the spec.
- Qwen3 4B model weights are Apache-2.0 licensed; this repository will not
  redistribute the weights.

## Sources

- https://docs.aws.amazon.com/sagemaker/latest/dg/model-customize-open-weight.html
- https://docs.aws.amazon.com/sagemaker/latest/dg/model-customize-open-weight-samples.html
- https://aws.amazon.com/sagemaker/ai/pricing/
- https://aws.amazon.com/blogs/machine-learning/impel-enhances-automotive-dealership-customer-experience-with-fine-tuned-llms-on-amazon-sagemaker/
- https://huggingface.co/Qwen/Qwen3-4B/blob/main/LICENSE
