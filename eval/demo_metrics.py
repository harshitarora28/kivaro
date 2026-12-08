"""Measure local extraction, memory build and investigation for three cases."""

from __future__ import annotations

import json
import platform
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

from memorymesh import llm
from memorymesh.agent import investigate
from memorymesh.scenario import load


def main() -> None:
    llm.disable("offline presentation measurements")
    rows = []
    for name in ("checkout-python", "search-node", "payments-postgres"):
        scenario = load(name)
        for _ in range(5):
            investigate(scenario.memory(), scenario.question, use_cloud=False)
        durations = []
        for _ in range(100):
            start = time.perf_counter()
            memory = scenario.memory()
            result = investigate(memory, scenario.question, use_cloud=False)
            durations.append((time.perf_counter() - start) * 1000)
        rows.append(
            {
                "scenario": name,
                "question": scenario.question,
                "records": len(memory.evidence),
                "median_ms": round(statistics.median(durations), 2),
                "p95_ms": round(sorted(durations)[94], 2),
                "input_tokens": 0,
                "output_tokens": 0,
                "model_calls": 0,
                "provider": result.provider,
                "citations": result.cited,
            }
        )
    report = {
        "measured_utc": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "method": (
            "Local CPU. 5 warmups then 100 runs per case. Timed evidence extraction + memory build + local investigation. "
            "Excludes file loading, UI rendering and network."
        ),
        "training": "None",
        "gpu": "None",
        "cloud_measurements": "Not captured",
        "scenarios": rows,
    }
    output = Path(__file__).resolve().parent.parent / "results" / "demo_metrics.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
