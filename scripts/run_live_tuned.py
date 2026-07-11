"""Evaluate one completed SageMaker SFT job and always tear down hosting resources."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import boto3
from sagemaker.core.helper.session_helper import Session
from sagemaker.core.resource_requirements import ResourceRequirements
from sagemaker.core.resources import ModelPackage
from sagemaker.serve.model_builder import ModelBuilder

from automotive_sales_llm.inference import invoke_prompt

REGION = "us-east-1"
IMAGE_URI = (
    "763104351884.dkr.ecr.us-east-1.amazonaws.com/"
    "djl-inference:0.36.0-lmi24.0.0-cu129"
)
DEFAULT_INSTANCE_TYPE = "ml.g5.2xlarge"
ENDPOINT_QUOTA_CODES = {
    "ml.g5.2xlarge": "L-9614C779",
    "ml.g5.4xlarge": "L-C1B9A48D",
    "ml.g5.8xlarge": "L-065D610E",
    "ml.g5.12xlarge": "L-65C4BD00",
    "ml.g6.12xlarge": "L-0A29AACF",
    "ml.g6.4xlarge": "L-DFB10FDE",
}
INSTANCE_ACCELERATORS = {
    "ml.g5.2xlarge": 1,
    "ml.g5.4xlarge": 1,
    "ml.g5.8xlarge": 1,
    "ml.g5.12xlarge": 4,
    "ml.g6.12xlarge": 4,
    "ml.g6.4xlarge": 1,
}
ROLE_NAME = "SageMaker-AutomotiveSales-ExecutionRole"
TEST_DATA = Path("data/processed/sft/test.jsonl")
MANIFEST_DATA = Path("data/processed/manifests/test.jsonl")
OUTPUT = Path("reports/private/tuned-predictions.jsonl")
RUN_METADATA = Path("reports/private/tuned-run.json")
MAX_LIVE_SECONDS = 2_800
STARTUP_HEALTH_TIMEOUT_SECONDS = 1_200


def main() -> None:
    """Deploy one completed SFT package, collect predictions, and delete resources."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-job-name", required=True)
    parser.add_argument(
        "--instance-type",
        choices=sorted(ENDPOINT_QUOTA_CODES),
        default=DEFAULT_INSTANCE_TYPE,
        help="Quota-positive hosting size; the default preserves the lowest-cost path.",
    )
    parser.add_argument(
        "--endpoint-name",
        help="Resume a previously created endpoint instead of creating a second endpoint.",
    )
    parser.add_argument(
        "--merged-model",
        action="store_true",
        help="Deploy the training job's merged tuned checkpoint as a standard model.",
    )
    args = parser.parse_args()
    instance_type = args.instance_type
    session = boto3.Session(region_name=REGION)
    iam = session.client("iam")
    sm = session.client("sagemaker")
    runtime = session.client("sagemaker-runtime")
    quotas = session.client("service-quotas")
    quota = quotas.get_service_quota(
        ServiceCode="sagemaker", QuotaCode=ENDPOINT_QUOTA_CODES[instance_type]
    )["Quota"]["Value"]
    if quota < 1:
        raise RuntimeError(f"{instance_type} endpoint quota is below one instance")

    training_job = sm.describe_training_job(TrainingJobName=args.training_job_name)
    if training_job["TrainingJobStatus"] != "Completed":
        raise RuntimeError("The selected SFT job is not completed")
    package_arn = training_job.get("OutputModelPackageArn")
    if not isinstance(package_arn, str) or not package_arn:
        raise RuntimeError("The completed SFT job has no output model package")
    merged_model_uri = (
        str(training_job["ModelArtifacts"]["S3ModelArtifacts"]).rstrip("/")
        + "/checkpoints/hf_merged/"
    )

    role_arn = iam.get_role(RoleName=ROLE_NAME)["Role"]["Arn"]
    account_id = session.client("sts").get_caller_identity()["Account"]
    bucket = f"sagemaker-{REGION}-{account_id}-automotive-sales"
    suffix = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    endpoint_name = args.endpoint_name or f"automotive-sales-tuned-{suffix}"
    model_name = endpoint_name
    started = datetime.now(UTC)
    deployed_at: datetime | None = None
    cleanup: dict[str, str] = {}
    failure: str | None = None

    prompts = [json.loads(line)["prompt"] for line in TEST_DATA.read_text().splitlines()]
    manifests = [json.loads(line) for line in MANIFEST_DATA.read_text().splitlines()]
    if len(prompts) != len(manifests) or len(prompts) != 300:
        raise ValueError("The frozen tuned evaluation must contain 300 aligned examples")

    sagemaker_session = Session(boto_session=session, default_bucket=bucket)
    model_package = ModelPackage.get(
        model_package_name=package_arn, session=session, region=REGION
    )
    if model_package is None:
        raise RuntimeError("The output model package could not be resolved")
    builder = ModelBuilder(
        model=model_package,
        role_arn=role_arn,
        image_uri=IMAGE_URI,
        instance_type=instance_type,
        sagemaker_session=sagemaker_session,
    )
    builder.accept_eula = True

    try:
        if args.merged_model:
            _create_merged_model(
                sm,
                model_name=model_name,
                role_arn=role_arn,
                model_data_uri=merged_model_uri,
            )
            _create_model_endpoint(
                sm,
                endpoint_name=endpoint_name,
                instance_type=instance_type,
                model_name=model_name,
            )
            _wait_for_endpoint_in_service(sm, endpoint_name)
        elif args.endpoint_name:
            _wait_for_endpoint_in_service(sm, endpoint_name)
        else:
            _create_customization_endpoint(
                sm,
                endpoint_name=endpoint_name,
                instance_type=instance_type,
                role_arn=role_arn,
            )
            _wait_for_endpoint_in_service(sm, endpoint_name)
        if not args.merged_model:
            builder.build(model_name=model_name)
            builder.deploy(
                endpoint_name=endpoint_name,
                instance_type=instance_type,
                initial_instance_count=1,
                inference_config=ResourceRequirements(
                    requests={
                        "num_accelerators": INSTANCE_ACCELERATORS[instance_type],
                        "num_cpus": 1,
                        "memory": 1_024,
                    }
                ),
                wait=True,
            )
        deployed_at = datetime.now(UTC)
        component_name = (
            None if args.merged_model else _inference_component_name(sm, endpoint_name)
        )
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        with OUTPUT.open("w", encoding="utf-8") as handle:
            for index, (prompt, manifest) in enumerate(zip(prompts, manifests, strict=True), 1):
                if (datetime.now(UTC) - deployed_at).total_seconds() > MAX_LIVE_SECONDS:
                    raise TimeoutError("Tuned evaluation exceeded its one-hour endpoint window")
                output = invoke_prompt(
                    client=runtime,
                    endpoint_name=endpoint_name,
                    inference_component_name=component_name,
                    prompt=prompt,
                    openai_compatible=args.merged_model,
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
        _delete_inference_components(
            sm, endpoint_name, cleanup, wait_for_deletion=False
        )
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
        _delete_inference_components(sm, endpoint_name, cleanup, wait_for_deletion=True)

        finished = datetime.now(UTC)
        output_sha256 = (
            hashlib.sha256(OUTPUT.read_bytes()).hexdigest() if OUTPUT.exists() else None
        )
        RUN_METADATA.parent.mkdir(parents=True, exist_ok=True)
        RUN_METADATA.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "system": "qwen3-4b-lora-sft",
                    "instance_type": instance_type,
                    "started_at": started.isoformat(),
                    "deployed_at": deployed_at.isoformat() if deployed_at else None,
                    "finished_at": finished.isoformat(),
                    "live_runtime_seconds": (
                        (finished - deployed_at).total_seconds() if deployed_at else 0
                    ),
                    "prediction_count": (
                        len(OUTPUT.read_text().splitlines()) if OUTPUT.exists() else 0
                    ),
                    "prediction_sha256": output_sha256,
                    "model_package_present": True,
                    "deployment_mode": (
                        "merged_tuned_checkpoint"
                        if args.merged_model
                        else "model_package"
                    ),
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


def _wait_for_endpoint_in_service(sm: object, endpoint_name: str) -> None:
    """Wait for an already-provisioning endpoint without creating a duplicate."""
    for _ in range(360):
        detail = sm.describe_endpoint(EndpointName=endpoint_name)
        status = detail["EndpointStatus"]
        if status == "InService":
            return
        if status == "Failed":
            raise RuntimeError(
                "Existing endpoint failed: "
                f"{detail.get('FailureReason', 'unknown reason')}"
            )
        time.sleep(10)
    raise TimeoutError("Existing endpoint did not reach InService within one hour")


def _create_customization_endpoint(
    sm: object,
    *,
    endpoint_name: str,
    instance_type: str,
    role_arn: str,
) -> None:
    """Create an inference-component endpoint with enough model startup time."""
    sm.create_endpoint_config(
        EndpointConfigName=endpoint_name,
        ProductionVariants=[
            {
                "VariantName": endpoint_name,
                "InstanceType": instance_type,
                "InitialInstanceCount": 1,
                "ContainerStartupHealthCheckTimeoutInSeconds": (
                    STARTUP_HEALTH_TIMEOUT_SECONDS
                ),
            }
        ],
        ExecutionRoleArn=role_arn,
    )
    sm.create_endpoint(
        EndpointName=endpoint_name,
        EndpointConfigName=endpoint_name,
    )


def _create_merged_model(
    sm: object,
    *,
    model_name: str,
    role_arn: str,
    model_data_uri: str,
) -> None:
    """Create a standard DJL model from the training job's merged checkpoint."""
    sm.create_model(
        ModelName=model_name,
        ExecutionRoleArn=role_arn,
        PrimaryContainer={
            "Image": IMAGE_URI,
            "ModelDataSource": {
                "S3DataSource": {
                    "S3Uri": model_data_uri,
                    "S3DataType": "S3Prefix",
                    "CompressionType": "None",
                }
            },
            "Environment": {
                "OPTION_MODEL_ID": "/opt/ml/model",
                "OPTION_ROLLING_BATCH": "vllm",
                "OPTION_TENSOR_PARALLEL_DEGREE": "1",
                "OPTION_MAX_MODEL_LEN": "4096",
                "SERVING_FEATURES": "vllm",
            },
        },
    )


def _create_model_endpoint(
    sm: object,
    *,
    endpoint_name: str,
    instance_type: str,
    model_name: str,
) -> None:
    """Create a conventional model-on-variant endpoint for merged weights."""
    sm.create_endpoint_config(
        EndpointConfigName=endpoint_name,
        ProductionVariants=[
            {
                "VariantName": "AllTraffic",
                "ModelName": model_name,
                "InstanceType": instance_type,
                "InitialInstanceCount": 1,
                "ContainerStartupHealthCheckTimeoutInSeconds": (
                    STARTUP_HEALTH_TIMEOUT_SECONDS
                ),
            }
        ],
    )
    sm.create_endpoint(
        EndpointName=endpoint_name,
        EndpointConfigName=endpoint_name,
    )


def _delete_inference_components(
    sm: object,
    endpoint_name: str,
    cleanup: dict[str, str],
    *,
    wait_for_deletion: bool,
) -> None:
    """Delete every inference component before deleting its endpoint."""
    client = sm
    try:
        response = client.list_inference_components(NameContains=endpoint_name)
        names = [
            item["InferenceComponentName"]
            for item in response.get("InferenceComponents", [])
            if item.get("EndpointName") == endpoint_name
        ]
        for name in names:
            try:
                client.delete_inference_component(InferenceComponentName=name)
            except client.exceptions.ClientError:
                continue
        if wait_for_deletion:
            for name in names:
                for _ in range(90):
                    try:
                        client.describe_inference_component(InferenceComponentName=name)
                    except client.exceptions.ClientError:
                        break
                    time.sleep(5)
            cleanup["inference_components"] = f"deleted_and_verified:{len(names)}"
        else:
            cleanup["inference_components"] = f"delete_requested:{len(names)}"
    except client.exceptions.ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "ClientError")
        cleanup["inference_components"] = f"not_deleted:{code}"


def _inference_component_name(sm: object, endpoint_name: str) -> str:
    """Wait until the model copy is loaded, then return its component name."""
    for _ in range(120):
        response = sm.list_inference_components(EndpointNameEquals=endpoint_name)
        items = response.get("InferenceComponents", [])
        failed = next(
            (item for item in items if item.get("InferenceComponentStatus") == "Failed"),
            None,
        )
        if failed:
            detail = sm.describe_inference_component(
                InferenceComponentName=failed["InferenceComponentName"]
            )
            raise RuntimeError(
                "Tuned inference component failed: "
                f"{detail.get('FailureReason', 'unknown reason')}"
            )
        ready = []
        for item in items:
            if item.get("InferenceComponentStatus") != "InService":
                continue
            detail = sm.describe_inference_component(
                InferenceComponentName=item["InferenceComponentName"]
            )
            if detail.get("RuntimeConfig", {}).get("CurrentCopyCount", 0) >= 1:
                ready.append(item)
        if ready:
            adapter = next(
                (
                    item
                    for item in ready
                    if str(item.get("InferenceComponentName", "")).endswith("-adapter")
                ),
                ready[0],
            )
            return str(adapter["InferenceComponentName"])
        time.sleep(10)
    raise TimeoutError("Tuned inference component did not load a copy within 20 minutes")


if __name__ == "__main__":
    main()
