import json
from io import BytesIO
from typing import Any

from automotive_sales_llm.inference import invoke_prompt


class FakeRuntimeClient:
    def __init__(self, response: object | None = None) -> None:
        self.request: dict[str, Any] | None = None
        self.response = response or [
            {"generated_text": '<think>hidden</think>\n{"task":"summarization"}'}
        ]

    def invoke_endpoint(self, **kwargs: Any) -> dict[str, object]:
        self.request = kwargs
        return {"Body": BytesIO(json.dumps(self.response).encode())}


def test_invoke_prompt_uses_qwen_payload_and_extracts_json() -> None:
    client = FakeRuntimeClient()

    output = invoke_prompt(client=client, endpoint_name="qwen-test", prompt="Summarize this")

    assert output == '{"task":"summarization"}'
    assert client.request is not None
    payload = json.loads(client.request["Body"])
    assert payload["inputs"].endswith("/no_think")
    assert payload["parameters"]["return_full_text"] is False
    assert client.request["EndpointName"] == "qwen-test"


def test_invoke_prompt_accepts_direct_djl_generated_text_object() -> None:
    client = FakeRuntimeClient(
        {"generated_text": '<think>hidden</think>\n{"task":"follow_up"}'}
    )

    output = invoke_prompt(client=client, endpoint_name="qwen-test", prompt="Follow up")

    assert output == '{"task":"follow_up"}'


def test_invoke_prompt_accepts_openai_chat_completion_object() -> None:
    client = FakeRuntimeClient(
        {"choices": [{"message": {"content": '{"task":"personalized_response"}'}}]}
    )

    output = invoke_prompt(client=client, endpoint_name="qwen-test", prompt="Reply")

    assert output == '{"task":"personalized_response"}'


def test_invoke_prompt_sets_inference_component_header_when_provided() -> None:
    client = FakeRuntimeClient()

    invoke_prompt(
        client=client,
        endpoint_name="qwen-test",
        inference_component_name="qwen-tuned-component",
        prompt="Summarize this",
    )

    assert client.request is not None
    assert client.request["InferenceComponentName"] == "qwen-tuned-component"
    payload = json.loads(client.request["Body"])
    assert "inputs" not in payload
    assert payload["model"] == "/opt/ml/model"
    assert payload["messages"][0]["content"].endswith("/no_think")
    assert payload["temperature"] == 0
    assert payload["stream"] is False


def test_invoke_prompt_can_use_openai_payload_without_component_header() -> None:
    client = FakeRuntimeClient()

    invoke_prompt(
        client=client,
        endpoint_name="qwen-merged",
        prompt="Summarize this",
        openai_compatible=True,
    )

    assert client.request is not None
    assert "InferenceComponentName" not in client.request
    payload = json.loads(client.request["Body"])
    assert payload["model"] == "/opt/ml/model"
    assert "messages" in payload
