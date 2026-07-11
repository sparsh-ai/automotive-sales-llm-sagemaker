"""Qwen endpoint request and response normalization."""

import json
import re
from typing import Any, Protocol

_THINKING = re.compile(r"<think>.*?</think>", re.DOTALL)


class ResponseBody(Protocol):
    def read(self) -> bytes: ...


class RuntimeClient(Protocol):
    def invoke_endpoint(self, **kwargs: Any) -> dict[str, object]: ...


def invoke_prompt(*, client: RuntimeClient, endpoint_name: str, prompt: str) -> str:
    """Invoke a Qwen JumpStart-compatible endpoint and return only the JSON answer."""
    payload = {
        "inputs": f"{prompt}\n/no_think",
        "parameters": {
            "max_new_tokens": 256,
            "do_sample": False,
            "return_full_text": False,
        },
    }
    response = client.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(payload),
    )
    body = response.get("Body")
    if body is None or not hasattr(body, "read"):
        raise ValueError("Endpoint response is missing a readable Body")
    raw = body.read()
    parsed: object = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, list) or not parsed or not isinstance(parsed[0], dict):
        raise ValueError("Endpoint response does not match the Qwen generated-text schema")
    generated = parsed[0].get("generated_text")
    if not isinstance(generated, str):
        raise ValueError("Endpoint response is missing generated_text")
    cleaned = _THINKING.sub("", generated).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end < start:
        return cleaned
    return cleaned[start : end + 1]
