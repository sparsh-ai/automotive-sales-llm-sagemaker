import json
from pathlib import Path

from automotive_sales_llm.aws import main
from automotive_sales_llm.aws_preflight import AwsClients


class ReadySts:
    def get_caller_identity(self) -> dict[str, object]:
        return {"Account": "111122223333"}


class ReadySageMaker:
    def list_domains(self) -> dict[str, object]:
        return {"Domains": [{}]}

    def describe_hub_content(self, **kwargs: object) -> dict[str, object]:
        del kwargs
        return {"HubContentStatus": "Available"}


class ReadyIam:
    def list_roles(self, **kwargs: object) -> dict[str, object]:
        del kwargs
        return {"Roles": [{"RoleName": "SageMakerExecution"}]}


class ReadyS3:
    def list_buckets(self) -> dict[str, object]:
        return {"Buckets": [{"Name": "sagemaker-test"}]}


class ReadyServiceQuotas:
    def get_service_quota(self, **kwargs: object) -> dict[str, object]:
        del kwargs
        return {"Quota": {"Value": 1.0}}


class Gateway:
    def __init__(self) -> None:
        self.submitted = False

    def submit(self, plan: object) -> str:
        del plan
        self.submitted = True
        return "test-job"


def _write_config(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "model_id": "huggingface-reasoning-qwen3-4b",
                "region": "us-east-1",
                "epochs": 3,
                "training_price_usd_per_million": 0.5,
                "total_budget_usd": 10.0,
                "model_package_group": "automotive-sales-qwen3",
                "training_s3_uri": "s3://example/train.jsonl",
                "validation_s3_uri": "s3://example/validation.jsonl",
                "output_s3_uri": "s3://example/output/",
                "role_arn": "arn:aws:iam::111122223333:role/SageMakerExecution",
            }
        )
    )


def test_submit_cli_is_dry_run_by_default(tmp_path: Path) -> None:
    config_path = tmp_path / "experiment.json"
    _write_config(config_path)
    gateway = Gateway()
    clients = AwsClients(
        sts=ReadySts(),
        sagemaker=ReadySageMaker(),
        iam=ReadyIam(),
        s3=ReadyS3(),
        service_quotas=ReadyServiceQuotas(),
    )

    exit_code = main(
        ["submit", "--config", str(config_path)],
        clients=clients,
        gateway=gateway,
        training_tokens=581_639,
    )

    assert exit_code == 0
    assert gateway.submitted is False
