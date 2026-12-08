"""Measure token usage and latency for representative Gemini requests."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memorymesh import Evidence, llm  # noqa: E402
from memorymesh.ask import ask  # noqa: E402
from memorymesh.demo_data import build_memory, t  # noqa: E402
from memorymesh.extract import extract  # noqa: E402

SCENARIOS = [
    ("1. Distorted forward", Evidence("S1", "Fwd: heads up: prod checkout is on python 3.12 now", "dev (slack)", "chat", t("09:48"))),
    (
        "2. Plan, not a fact",
        Evidence("S2", "Checkout prod migration to Python 3.12 is scheduled for Friday", "platform (confluence)", "plan", t("09:30")),
    ),
    (
        "3. Hedged rumour",
        Evidence("S3", "isn't live checkout already on py 3.13? pretty sure I saw it", "omar (slack)", "chat", t("10:10")),
    ),
]
QUESTION = "What could the on-call engineer have known at 10:05 about prod checkout?"


def main():
    if not llm.available():
        print("Set GEMINI_API_KEY to run this benchmark.")
        return
    for name, ev in SCENARIOS:
        claims, method = extract(ev)
        print(f"{name}: {method} -> " + ", ".join(f"{c.entity} {c.value} env={c.env} {c.modality}" for c in claims))
    from memorymesh import scenario
    from memorymesh.agent import investigate

    inv = investigate(
        scenario.load("checkout-python").memory(), "Did the Python upgrade precede the 10:05 checkout failure?", use_cloud=True
    )
    print(inv.provider)
    if inv.notice:
        print(inv.notice)
    print("\nInvestigator steps: " + " -> ".join(s.tool for s in inv.steps))
    print(inv.answer or inv.error)
    print(f"Citations verified: {not inv.unknown_citations} {inv.cited}")
    r = ask(build_memory(), QUESTION, t("10:40"))
    print(f"\nQuestion routed by {r.planner} to `{r.plan.tool}`\n{r.text}\n")
    print(f"{'task':12} {'model':18} {'in tok':>7} {'out tok':>8} {'latency':>9}")
    for u in llm.USAGE_LOG:
        print(
            f"{u['task']:12} {u.get('model', ''):18} {u.get('input_tokens', '-'):>7} {u.get('output_tokens', '-'):>8} {u['latency_ms']:>7} ms"
        )


if __name__ == "__main__":
    main()
