import json
from io import BytesIO
from typing import Any

from automotive_sales_llm.inference import invoke_prompt


class FakeRuntimeClient:
    def __init__(self) -> None:
        self.request: dict[str, Any] | None = None

    def invoke_endpoint(self, **kwargs: Any) -> dict[str, object]:
        self.request = kwargs
        response = [{"generated_text": '<think>hidden</think>\n{"task":"summarization"}'}]
        return {"Body": BytesIO(json.dumps(response).encode())}


def test_invoke_prompt_uses_qwen_payload_and_extracts_json() -> None:
    client = FakeRuntimeClient()

    output = invoke_prompt(client=client, endpoint_name="qwen-test", prompt="Summarize this")

    assert output == '{"task":"summarization"}'
    assert client.request is not None
    payload = json.loads(client.request["Body"])
    assert payload["inputs"].endswith("/no_think")
    assert payload["parameters"]["return_full_text"] is False
    assert client.request["EndpointName"] == "qwen-test"
