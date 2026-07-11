"""Narrow SageMaker SDK v3 gateway for the approved SFT operation."""

from collections.abc import Callable
from typing import Any, Protocol, cast

from automotive_sales_llm.aws_plan import SubmissionPlan


class FineTuningOptions(Protocol):
    max_epochs: int | None


class TrainingJob(Protocol):
    training_job_name: str


class Trainer(Protocol):
    hyperparameters: FineTuningOptions

    def train(self, *, wait: bool) -> TrainingJob: ...


TrainerFactory = Callable[..., Trainer]


class SageMakerTrainingGateway:
    """Construct and submit exactly one non-blocking LoRA SFT job."""

    def __init__(self, trainer_factory: TrainerFactory | None = None) -> None:
        self._trainer_factory = trainer_factory

    def submit(self, plan: SubmissionPlan) -> str:
        factory = self._trainer_factory or _default_trainer_factory(plan.region)
        trainer = factory(
            model=plan.model_id,
            training_type=plan.training_type,
            model_package_group=plan.model_package_group,
            training_dataset=plan.training_s3_uri,
            validation_dataset=plan.validation_s3_uri,
            s3_output_path=plan.output_s3_uri,
            role=plan.role_arn,
        )
        trainer.hyperparameters.max_epochs = plan.epochs
        job = trainer.train(wait=False)
        return job.training_job_name


def _default_trainer_factory(region: str) -> TrainerFactory:
    def create(**kwargs: Any) -> Trainer:
        import boto3  # type: ignore[import-untyped]
        from sagemaker.core.helper.session_helper import Session  # type: ignore[import-untyped]
        from sagemaker.train import SFTTrainer  # type: ignore[import-untyped]

        boto_session = boto3.Session(region_name=region)
        sagemaker_session = Session(boto_session=boto_session)
        return cast(Trainer, SFTTrainer(sagemaker_session=sagemaker_session, **kwargs))

    return create
