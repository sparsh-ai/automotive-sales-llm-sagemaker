"""Read-only AWS readiness checks with redacted output."""

from dataclasses import dataclass
from typing import Protocol, cast

from pydantic import BaseModel, ConfigDict


class StsClient(Protocol):
    def get_caller_identity(self) -> dict[str, object]: ...


class SageMakerClient(Protocol):
    def list_domains(self) -> dict[str, object]: ...

    def describe_hub_content(self, **kwargs: object) -> dict[str, object]: ...


class IamClient(Protocol):
    def list_roles(self, **kwargs: object) -> dict[str, object]: ...


class S3Client(Protocol):
    def list_buckets(self) -> dict[str, object]: ...


@dataclass(frozen=True)
class AwsClients:
    sts: StsClient
    sagemaker: SageMakerClient
    iam: IamClient
    s3: S3Client


class PreflightReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: str
    checks: dict[str, bool]
    blockers: list[str]


def assess_preflight(clients: AwsClients) -> PreflightReport:
    """Check identity, domain, role, bucket, and Qwen Hub availability without writes."""
    identity = clients.sts.get_caller_identity()
    domains = _items(clients.sagemaker.list_domains(), "Domains")
    roles = _items(clients.iam.list_roles(MaxItems=1000), "Roles")
    buckets = _items(clients.s3.list_buckets(), "Buckets")
    hub = clients.sagemaker.describe_hub_content(
        HubName="SageMakerPublicHub",
        HubContentType="Model",
        HubContentName="huggingface-reasoning-qwen3-4b",
    )
    checks = {
        "identity": isinstance(identity.get("Account"), str),
        "studio_domain": bool(domains),
        "execution_role": any(
            "sagemaker" in str(role.get("RoleName", "")).lower() for role in roles
        ),
        "s3_bucket": any(
            str(bucket.get("Name", "")).lower().startswith("sagemaker-")
            for bucket in buckets
        ),
        "qwen3_4b_available": hub.get("HubContentStatus") == "Available",
    }
    blocker_names = {
        "identity": "AWS identity is unavailable",
        "studio_domain": "SageMaker Studio domain is missing",
        "execution_role": "SageMaker execution role is missing",
        "s3_bucket": "SageMaker S3 bucket is missing",
        "qwen3_4b_available": "Qwen3 4B customization asset is unavailable",
    }
    blockers = [blocker_names[key] for key, passed in checks.items() if not passed]
    return PreflightReport(
        status="blocked" if blockers else "ready",
        checks=checks,
        blockers=blockers,
    )


def default_clients(region: str = "us-east-1") -> AwsClients:
    """Create boto3 clients lazily so local-only installs remain lightweight."""
    import boto3  # type: ignore[import-untyped]

    session = boto3.Session(region_name=region)
    return AwsClients(
        sts=cast(StsClient, session.client("sts")),
        sagemaker=cast(SageMakerClient, session.client("sagemaker")),
        iam=cast(IamClient, session.client("iam")),
        s3=cast(S3Client, session.client("s3")),
    )


def _items(response: dict[str, object], key: str) -> list[dict[str, object]]:
    value = response.get(key)
    if not isinstance(value, list):
        return []
    return [cast(dict[str, object], item) for item in value if isinstance(item, dict)]
