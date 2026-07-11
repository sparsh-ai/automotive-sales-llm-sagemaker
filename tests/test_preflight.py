from automotive_sales_llm.aws import main
from automotive_sales_llm.aws_preflight import AwsClients, assess_preflight


class Sts:
    def get_caller_identity(self) -> dict[str, object]:
        return {"Account": "111122223333", "Arn": "redacted"}


class SageMaker:
    def __init__(self, *, domains: int, model_available: bool) -> None:
        self.domains = domains
        self.model_available = model_available

    def list_domains(self) -> dict[str, object]:
        return {"Domains": [{}] * self.domains}

    def describe_hub_content(self, **kwargs: object) -> dict[str, object]:
        del kwargs
        return {"HubContentStatus": "Available" if self.model_available else "Unavailable"}


class Iam:
    def __init__(self, *, roles: int) -> None:
        self.roles = roles

    def list_roles(self, **kwargs: object) -> dict[str, object]:
        del kwargs
        return {
            "Roles": [
                {"RoleName": f"SageMakerExecution{index}"} for index in range(self.roles)
            ]
        }


class S3:
    def __init__(self, *, buckets: int) -> None:
        self.buckets = buckets

    def list_buckets(self) -> dict[str, object]:
        return {"Buckets": [{"Name": f"sagemaker-test-{index}"} for index in range(self.buckets)]}


class ServiceQuotas:
    def __init__(self, *, training_jobs: float, endpoint_instances: float) -> None:
        self.values = {
            "L-92BDBBEF": training_jobs,
            "L-9614C779": endpoint_instances,
        }

    def get_service_quota(self, **kwargs: object) -> dict[str, object]:
        code = str(kwargs["QuotaCode"])
        return {"Quota": {"Value": self.values[code]}}


def test_assess_preflight_passes_when_required_resources_exist() -> None:
    clients = AwsClients(
        sts=Sts(),
        sagemaker=SageMaker(domains=1, model_available=True),
        iam=Iam(roles=1),
        s3=S3(buckets=1),
        service_quotas=ServiceQuotas(training_jobs=1, endpoint_instances=1),
    )

    report = assess_preflight(clients)

    assert report.status == "ready"
    assert report.blockers == []


def test_assess_preflight_names_missing_account_setup() -> None:
    clients = AwsClients(
        sts=Sts(),
        sagemaker=SageMaker(domains=0, model_available=True),
        iam=Iam(roles=0),
        s3=S3(buckets=0),
        service_quotas=ServiceQuotas(training_jobs=1, endpoint_instances=1),
    )

    report = assess_preflight(clients)

    assert report.status == "blocked"
    assert report.blockers == [
        "SageMaker Studio domain is missing",
        "SageMaker execution role is missing",
        "SageMaker S3 bucket is missing",
    ]


def test_preflight_cli_returns_nonzero_for_blocked_account() -> None:
    clients = AwsClients(
        sts=Sts(),
        sagemaker=SageMaker(domains=0, model_available=True),
        iam=Iam(roles=0),
        s3=S3(buckets=0),
        service_quotas=ServiceQuotas(training_jobs=1, endpoint_instances=1),
    )

    assert main(["preflight"], clients=clients) == 1


def test_assess_preflight_blocks_zero_live_capacity_quotas() -> None:
    clients = AwsClients(
        sts=Sts(),
        sagemaker=SageMaker(domains=1, model_available=True),
        iam=Iam(roles=1),
        s3=S3(buckets=1),
        service_quotas=ServiceQuotas(training_jobs=0, endpoint_instances=0),
    )

    report = assess_preflight(clients)

    assert report.status == "blocked"
    assert report.blockers == [
        "Serverless model customization job quota is below one",
        "ml.g5.2xlarge endpoint quota is below one",
    ]
