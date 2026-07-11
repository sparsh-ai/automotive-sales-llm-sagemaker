"""Run the frozen Qwen3 prompt-only baseline and always tear down hosting resources."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import boto3
from sagemaker.core.helper.session_helper import Session
from sagemaker.core.jumpstart.configs import JumpStartConfig
from sagemaker.serve.model_builder import ModelBuilder
from sagemaker.train.configs import Compute

from automotive_sales_llm.inference import invoke_prompt

REGION = "us-east-1"
MODEL_ID = "huggingface-reasoning-qwen3-4b"
MODEL_VERSION = "1.37.0"
INSTANCE_TYPE = "ml.g5.xlarge"
ENDPOINT_QUOTA_CODE = "L-1928E07B"
ROLE_NAME = "SageMaker-AutomotiveSales-ExecutionRole"
TEST_DATA = Path("data/processed/sft/test.jsonl")
MANIFEST_DATA = Path("data/processed/manifests/test.jsonl")
OUTPUT = Path("reports/private/baseline-predictions.jsonl")
RUN_METADATA = Path("reports/private/baseline-run.json")


def main() -> None:
    """Deploy the frozen base model, collect all predictions, and delete resources."""
    session = boto3.Session(region_name=REGION)
    iam = session.client("iam")
    sm = session.client("sagemaker")
    runtime = session.client("sagemaker-runtime")
    quotas = session.client("service-quotas")
    quota = quotas.get_service_quota(
        ServiceCode="sagemaker", QuotaCode=ENDPOINT_QUOTA_CODE
    )["Quota"]["Value"]
    if quota < 1:
        raise RuntimeError(f"{INSTANCE_TYPE} endpoint quota is below one instance")
    role_arn = iam.get_role(RoleName=ROLE_NAME)["Role"]["Arn"]
    account_id = session.client("sts").get_caller_identity()["Account"]
    bucket = f"sagemaker-{REGION}-{account_id}-automotive-sales"
    suffix = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    model_name = f"automotive-sales-base-{suffix}"
    endpoint_name = f"automotive-sales-base-{suffix}"
    started = datetime.now(UTC)
    deployed_at: datetime | None = None
    cleanup: dict[str, str] = {}
    failure: str | None = None

    prompts = [json.loads(line)["prompt"] for line in TEST_DATA.read_text().splitlines()]
    manifests = [json.loads(line) for line in MANIFEST_DATA.read_text().splitlines()]
    if len(prompts) != len(manifests) or len(prompts) != 300:
        raise ValueError("The frozen baseline must contain exactly 300 aligned examples")

    sagemaker_session = Session(boto_session=session, default_bucket=bucket)
    builder = ModelBuilder.from_jumpstart_config(
        jumpstart_config=JumpStartConfig(model_id=MODEL_ID, model_version=MODEL_VERSION),
        role_arn=role_arn,
        compute=Compute(instance_type=INSTANCE_TYPE, instance_count=1),
        sagemaker_session=sagemaker_session,
    )

    try:
        builder.build(model_name=model_name)
        builder.deploy(
            endpoint_name=endpoint_name,
            instance_type=INSTANCE_TYPE,
            initial_instance_count=1,
            wait=True,
        )
        deployed_at = datetime.now(UTC)
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with OUTPUT.open("w", encoding="utf-8") as handle:
            for index, (prompt, manifest) in enumerate(zip(prompts, manifests, strict=True), 1):
                output = invoke_prompt(
                    client=runtime,
                    endpoint_name=endpoint_name,
                    prompt=prompt,
                )
                handle.write(
                    json.dumps(
                        {"example_id": manifest["example_id"], "output": output},
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                handle.flush()
                if index % 25 == 0:
                    print(json.dumps({"predictions_complete": index}), flush=True)
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        for resource, delete in (
            ("endpoint", lambda: sm.delete_endpoint(EndpointName=endpoint_name)),
            (
                "endpoint_config",
                lambda: sm.delete_endpoint_config(EndpointConfigName=endpoint_name),
            ),
            ("model", lambda: sm.delete_model(ModelName=model_name)),
        ):
            try:
                delete()
                cleanup[resource] = "delete_requested"
            except sm.exceptions.ClientError as exc:
                code = exc.response.get("Error", {}).get("Code", "ClientError")
                cleanup[resource] = f"not_deleted:{code}"

        if cleanup.get("endpoint") == "delete_requested":
            for _ in range(90):
                try:
                    sm.describe_endpoint(EndpointName=endpoint_name)
                except sm.exceptions.ClientError:
                    cleanup["endpoint"] = "deleted_and_verified"
                    break
                time.sleep(10)

        finished = datetime.now(UTC)
        output_sha256 = (
            hashlib.sha256(OUTPUT.read_bytes()).hexdigest() if OUTPUT.exists() else None
        )
        RUN_METADATA.parent.mkdir(parents=True, exist_ok=True)
        RUN_METADATA.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "system": "qwen3-4b-frozen-prompt-baseline",
                    "model_id": MODEL_ID,
                    "model_version": MODEL_VERSION,
                    "instance_type": INSTANCE_TYPE,
                    "started_at": started.isoformat(),
                    "deployed_at": deployed_at.isoformat() if deployed_at else None,
                    "finished_at": finished.isoformat(),
                    "billable_runtime_seconds_upper_bound": (
                        (finished - deployed_at).total_seconds() if deployed_at else 0
                    ),
                    "prediction_count": (
                        len(OUTPUT.read_text().splitlines()) if OUTPUT.exists() else 0
                    ),
                    "prediction_sha256": output_sha256,
                    "cleanup": cleanup,
                    "failure": failure,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"cleanup": cleanup, "run_metadata": str(RUN_METADATA)}))


if __name__ == "__main__":
    main()
