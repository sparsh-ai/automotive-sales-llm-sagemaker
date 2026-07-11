"""Read-only AWS preflight command."""

import argparse
import json
from collections.abc import Sequence

from automotive_sales_llm.aws_preflight import AwsClients, assess_preflight, default_clients


def main(argv: Sequence[str] | None = None, *, clients: AwsClients | None = None) -> int:
    """Run a redacted, read-only AWS readiness report."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    preflight = subparsers.add_parser("preflight")
    preflight.add_argument("--region", default="us-east-1", choices=["us-east-1"])
    args = parser.parse_args(argv)

    selected_clients = clients or default_clients(args.region)
    report = assess_preflight(selected_clients)
    print(json.dumps(report.model_dump(), indent=2, sort_keys=True))
    return 0 if report.status == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
