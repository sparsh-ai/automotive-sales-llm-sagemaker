"""Qwen endpoint request and response normalization."""

import json
import re
from typing import Any, Protocol

_THINKING = re.compile(r"<think>.*?</think>", re.DOTALL)


class ResponseBody(Protocol):
    def read(self) -> bytes: ...


class RuntimeClient(Protocol):
    def invoke_endpoint(self, **kwargs: Any) -> dict[str, object]: ...


def invoke_prompt(
    *,
    client: RuntimeClient,
    endpoint_name: str,
    prompt: str,
    inference_component_name: str | None = None,
    openai_compatible: bool = False,
) -> str:
    """Invoke a Qwen JumpStart-compatible endpoint and return only the JSON answer."""
    if inference_component_name or openai_compatible:
        payload = {
            "model": "/opt/ml/model",
            "messages": [{"role": "user", "content": f"{prompt}\n/no_think"}],
            "max_tokens": 256,
            "temperature": 0,
            "stream": False,
        }
    else:
        payload = {
            "inputs": f"{prompt}\n/no_think",
            "parameters": {
                "max_new_tokens": 256,
                "do_sample": False,
                "return_full_text": False,
            },
        }
    request: dict[str, object] = {
        "EndpointName": endpoint_name,
        "ContentType": "application/json",
        "Accept": "application/json",
        "Body": json.dumps(payload),
    }
    if inference_component_name:
        request["InferenceComponentName"] = inference_component_name
    response = client.invoke_endpoint(**request)
    body = response.get("Body")
    if body is None or not hasattr(body, "read"):
        raise ValueError("Endpoint response is missing a readable Body")
    raw = body.read()
    parsed: object = json.loads(raw.decode("utf-8"))
    generated = _generated_text(parsed)
    cleaned = _THINKING.sub("", generated).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end < start:
        return cleaned
    return cleaned[start : end + 1]


def _generated_text(parsed: object) -> str:
    """Normalize current JumpStart DJL and OpenAI-compatible response envelopes."""
    candidate: object = parsed
    if isinstance(parsed, list) and parsed:
        candidate = parsed[0]
    if isinstance(candidate, dict):
        generated = candidate.get("generated_text")
        if isinstance(generated, str):
            return generated
        choices = candidate.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message")
            content = message.get("content") if isinstance(message, dict) else None
            if isinstance(content, str):
                return content
            text = choices[0].get("text")
            if isinstance(text, str):
                return text
    keys = sorted(candidate) if isinstance(candidate, dict) else []
    raise ValueError(
        "Endpoint response does not match a supported Qwen response envelope; "
        f"top_level={type(parsed).__name__}, keys={keys}"
    )
