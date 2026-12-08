"""Measure ingest and query cost as the evidence store grows."""

from __future__ import annotations

import random
import statistics
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memorymesh import Claim, Evidence, Memory  # noqa: E402

BASE = datetime(2026, 12, 8)


def build(n: int, services: int, seed: int = 0) -> tuple[Memory, float]:
    rng = random.Random(seed)
    m = Memory()
    t0 = time.perf_counter()
    for i in range(n):
        at = BASE + timedelta(seconds=30 * i)
        svc = f"svc{rng.randrange(services)}"
        eid = f"E{i}"
        if i % 10 == 0:
            ev = Evidence(eid, "deploy", "ci", "deploy_log", at)
            c = Claim(eid + ".c", eid, svc, "python_version", rng.choice(["3.10", "3.11", "3.12"]), "prod", event_time=at)
        else:
            fwd = f"E{i - 1}" if i % 3 == 0 and i % 10 != 1 else None
            ev = Evidence(eid, "chat", f"user{rng.randrange(50)}", "chat", at, forwarded_from=fwd)
            c = Claim(
                eid + ".c", eid, svc, "python_version", rng.choice(["3.10", "3.11", "3.12", "3.13"]), rng.choice(["prod", "staging", None])
            )
        m.add(ev, [c])
    return m, time.perf_counter() - t0


def main() -> None:
    print(f"{'evidence':>9} {'services':>9} {'ingest total':>13} {'per message':>12} {'query median':>13}")
    for n in (250, 1000, 4000):
        for services in (1, 50):
            m, secs = build(n, services)
            end = BASE + timedelta(seconds=30 * n)
            qs = []
            for _ in range(200):
                at = BASE + timedelta(seconds=random.uniform(0, 30 * n))
                t0 = time.perf_counter()
                m.value_at("svc0", "python_version", "prod", at=at, known_at=end)
                qs.append(time.perf_counter() - t0)
            print(f"{n:>9} {services:>9} {secs:>11.2f} s {1000 * secs / n:>9.2f} ms {1000 * statistics.median(qs):>10.2f} ms")


if __name__ == "__main__":
    main()
