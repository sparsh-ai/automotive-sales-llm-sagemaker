# Security policy

## Supported versions

Only the current `main` branch is supported while this repository remains an experiment.

## Reporting a vulnerability

Do not open a public issue containing credentials, account identifiers, signed URLs, private
model artifacts, customer data, or exploit details. Use GitHub's private vulnerability reporting
for the repository once enabled.

## Experiment security boundaries

- AWS credentials are resolved from the operator environment and are never stored in the repo.
- Paid submission is dry-run by default and requires an exact displayed-cost confirmation.
- Training and validation artifacts use a dedicated SageMaker S3 prefix.
- Temporary endpoints must be deleted and verified after evidence capture.
- Model outputs remain drafts requiring human review.
