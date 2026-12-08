"""Capture the executing Python interpreter as one Kivaro CSV record."""

import argparse
import csv
import platform
import re
from datetime import UTC, datetime
from uuid import uuid4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--service", required=True, help="Service label for the interpreter being observed")
    parser.add_argument("--env", required=True, help="Environment of this interpreter")
    parser.add_argument("--output", required=True, help="New CSV file to create")
    args = parser.parse_args()
    if not re.fullmatch(r"[\w-]+", args.service):
        parser.error("Use letters, digits, underscores or dashes for the service.")
    timestamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M")
    runtime = platform.python_version()
    message = f"RUNTIME OBSERVED service={args.service} env={args.env} runtime=python{runtime} at={timestamp}"
    try:
        with open(args.output, "x", encoding="utf-8", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["id", "arrival", "source", "kind", "text", "forwarded_from"])
            writer.writerow([f"obs-{uuid4().hex}", timestamp, "python-runtime-probe", "runtime_probe", message, ""])
    except OSError as exc:
        parser.exit(1, f"Could not write {args.output}: {exc}\n")
    print(f"Recorded Python {runtime} at {timestamp} UTC in {args.output}.")


if __name__ == "__main__":
    main()
