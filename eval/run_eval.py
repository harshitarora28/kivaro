"""Score the resolution policy and baselines against generated incident timelines."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.generate import Incident, dataset, generate  # noqa: E402
from memorymesh import Memory, Policy  # noqa: E402

Query = Callable[[Incident, datetime, datetime | None], str | None]


def build(inc: Incident, policy: Policy, extractor=None) -> Memory:
    """Ingest an incident. With an extractor, services are learned from machine records as they arrive."""
    m = Memory(policy)
    known: list[str] = []
    for ev, gold in inc.stream:
        if extractor is None:
            claims = [_copy(c) for c in gold]
        else:
            claims, _ = extractor(ev, tuple(known))
            known += [c.entity for c in claims if ev.kind in ("deploy_log", "runtime_probe") and c.entity not in known]
        m.add(ev, claims)
    return m


def _copy(c):
    from dataclasses import replace

    return replace(c)


def raw_claims(inc: Incident):
    """(evidence, claim) pairs as stated in the messages, for the baselines."""
    return [(ev, c) for ev, cs in inc.stream for c in cs]


def latest_wins(inc: Incident, at: datetime, known_at: datetime | None) -> str | None:
    """Latest message about prod (or with no environment) wins, by arrival order."""
    best = None
    for ev, c in raw_claims(inc):
        if c.modality != "completed" or c.env not in ("prod", None):
            continue
        if ev.arrival > at or (known_at and ev.arrival > known_at):
            continue
        if best is None or ev.arrival >= best[0].arrival:
            best = (ev, c)
    return best[1].value if best else None


def prefer_deploy(inc: Incident, at: datetime, known_at: datetime | None) -> str | None:
    """Latest prod deploy record wins (arrival order); falls back to latest message if no record."""
    best = None
    for ev, c in raw_claims(inc):
        if ev.kind != "deploy_log" or c.env != "prod":
            continue
        if ev.arrival > at or (known_at and ev.arrival > known_at):
            continue
        if best is None or ev.arrival >= best[0].arrival:
            best = (ev, c)
    return best[1].value if best else latest_wins(inc, at, known_at)


def memorymesh(policy: Policy, extractor=None) -> Query:
    cache: dict[str, Memory] = {}

    def q(inc: Incident, at: datetime, known_at: datetime | None) -> str | None:
        if inc.id not in cache:
            cache[inc.id] = build(inc, policy, extractor)
        return cache[inc.id].value_at(inc.service, inc.attribute, "prod", at=at, known_at=known_at).value

    return q


SYSTEMS: dict[str, Query] = {
    "latest message wins": latest_wins,
    "prefer deploy logs": prefer_deploy,
    "Kivaro (full)": memorymesh(Policy()),
    "  - no provenance": memorymesh(Policy(use_provenance=False)),
    "  - no event time": memorymesh(Policy(use_event_time=False)),
    "  - no env scope": memorymesh(Policy(use_scope=False)),
}


COUNT_KEYS = ("false_accepted", "false_presented", "genuine_accepted", "genuine_presented", "time_correct", "time_questions")
METRICS = {  # name: (numerator, denominator)
    "false_rate": ("false_accepted", "false_presented"),
    "genuine_rate": ("genuine_accepted", "genuine_presented"),
    "time_accuracy": ("time_correct", "time_questions"),
}


def score(incidents: list[Incident], q: Query) -> dict:
    """Score one system. Also returns per-incident tallies for the cluster bootstrap."""
    s = defaultdict(int)
    by_kind = defaultdict(lambda: [0, 0])
    per_incident = []
    for inc in incidents:
        before = {k: s[k] for k in COUNT_KEYS}
        _score_incident(inc, q, s, by_kind)
        per_incident.append([s[k] - before[k] for k in COUNT_KEYS])
    return {"counts": dict(s), "by_kind": {k: tuple(v) for k, v in by_kind.items()}, "per_incident": per_incident}


def bootstrap(per_incident: list[list[int]], b: int = 2000, seed: int = 0) -> dict:
    """95% percentile intervals, resampling whole incidents (messages within an incident are not independent)."""
    import numpy as np

    arr = np.asarray(per_incident, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(b, len(arr)))
    sums = arr[idx].sum(axis=1)
    out = {}
    for name, (num, den) in METRICS.items():
        i, j = COUNT_KEYS.index(num), COUNT_KEYS.index(den)
        rates = sums[:, i] / np.maximum(sums[:, j], 1)
        out[name] = (float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5)))
    return out


def paired_difference(a: list[list[int]], b: list[list[int]], metric: str, n: int = 2000, seed: int = 1) -> tuple[float, float, float]:
    """Point estimate and 95% interval for rate(a) - rate(b) on the same incidents."""
    import numpy as np

    A, B = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    num, den = METRICS[metric]
    i, j = COUNT_KEYS.index(num), COUNT_KEYS.index(den)
    point = A[:, i].sum() / A[:, j].sum() - B[:, i].sum() / B[:, j].sum()
    idx = np.random.default_rng(seed).integers(0, len(A), size=(n, len(A)))
    sa, sb = A[idx].sum(axis=1), B[idx].sum(axis=1)
    diffs = sa[:, i] / np.maximum(sa[:, j], 1) - sb[:, i] / np.maximum(sb[:, j], 1)
    return float(point), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def _score_incident(inc: Incident, q: Query, s: dict, by_kind: dict) -> None:
    ev_index = {ev.id: ev for ev, _ in inc.stream}
    for st in inc.stories:
        if "genuine" in st.kind:
            ok = q(inc, st.check_at, st.check_at) == st.value
            s["genuine_presented"] += 1
            s["genuine_accepted"] += ok
            by_kind[st.kind][0] += ok
            by_kind[st.kind][1] += 1
            continue
        # A false story is accepted if, right after any of its messages arrives,
        # the system believes the story's value while the truth at that moment differs.
        false_any, accepted = False, False
        for eid in st.evidence:
            t = ev_index[eid].arrival
            if inc.truth(t) == st.value:
                continue
            false_any = True
            if q(inc, t, t) == st.value:
                accepted = True
        if false_any:
            s["false_presented"] += 1
            s["false_accepted"] += accepted
            by_kind[st.kind][0] += accepted
            by_kind[st.kind][1] += 1
    for t in inc.questions:
        s["time_questions"] += 1
        s["time_correct"] += q(inc, t, None) == inc.truth(t)


def pct(a, b):
    return f"{a}/{b} ({100 * a / b:.0f}%)" if b else "-"


def rumor_curve(max_k: int = 10, per_k: int = 30) -> dict:
    """False-acceptance rate vs number of forwards of a wrong rumour (verified prod record exists)."""
    out = {name: [] for name in SYSTEMS}
    for k in range(max_k + 1):
        incs = [
            generate(
                50_000 + 100 * k + i,
                "test",
                force=dict(
                    rumor=True,
                    rumor_forwards=k,
                    staging=False,
                    plan=False,
                    backfill=False,
                    ambiguous=False,
                    independent_wrong=False,
                    unlinked_copies=False,
                    rollback=False,
                ),
            )
            for i in range(per_k)
        ]
        for name, fn in SYSTEMS.items():
            fresh = fn if not name.startswith(("Kivaro", "  -")) else _fresh(name)
            c = score(incs, fresh)["by_kind"].get("rumor", (0, 0))
            out[name].append(c[0] / c[1] if c[1] else 0.0)
    return out


def _fresh(name: str) -> Query:
    pol = {
        "Kivaro (full)": Policy(),
        "  - no provenance": Policy(use_provenance=False),
        "  - no event time": Policy(use_event_time=False),
        "  - no env scope": Policy(use_scope=False),
    }[name]
    return memorymesh(pol)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=240, help="held-out test incidents")
    ap.add_argument("--e2e", action="store_true", help="also run Kivaro from raw text through the extractor")
    args = ap.parse_args()

    test = dataset("test", args.n)
    systems = dict(SYSTEMS)
    e2e_note = None
    if args.e2e:
        from memorymesh.extract import extract

        systems["Kivaro (raw text -> extractor)"] = memorymesh(
            Policy(), extractor=lambda ev, known: extract(ev, use_llm=False, known_services=known)
        )
        e2e_note = "offline rules"

    results = {}
    t0 = time.perf_counter()
    for name, fn in systems.items():
        results[name] = score(test, fn)
    elapsed = time.perf_counter() - t0

    n_ev = sum(len(i.stream) for i in test)
    print(f"\nHeld-out test set: {len(test)} incidents, {n_ev} messages (seeds 10000+, unseen wording)\n")
    hdr = f"{'system':38} {'false updates accepted ↓':>26} {'genuine updates accepted ↑':>28} {'answer-at-time accuracy ↑':>27}"
    print(hdr)
    print("-" * len(hdr))
    for name, r in results.items():
        c = r["counts"]
        print(
            f"{name:38} {pct(c['false_accepted'], c['false_presented']):>26} "
            f"{pct(c['genuine_accepted'], c['genuine_presented']):>28} {pct(c['time_correct'], c['time_questions']):>27}"
        )

    print("\n95% intervals (cluster bootstrap over incidents, 2000 resamples)")
    for name, r in results.items():
        r["ci95"] = bootstrap(r["per_incident"])
        ci = r["ci95"]
        print(f"{name:38} " + "   ".join(f"{m} [{100 * lo:.1f}, {100 * hi:.1f}]" for m, (lo, hi) in ci.items()))

    full = results["Kivaro (full)"]["per_incident"]
    print("\nPaired differences, Kivaro minus baseline (percentage points, 95% interval)")
    paired = {}
    for base in ("latest message wins", "prefer deploy logs"):
        paired[base] = {}
        row = []
        for m in METRICS:
            d, lo, hi = paired_difference(full, results[base]["per_incident"], m)
            paired[base][m] = (d, lo, hi)
            row.append(f"{m} {100 * d:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]")
        print(f"  vs {base:30} " + "   ".join(row))
    if e2e_note:
        print(f"\nExtractor used for the raw-text row: {e2e_note}")

    kinds = [
        "rumor",
        "staging_leak",
        "plan",
        "backfill",
        "ambiguous",
        "genuine_update",
        "hard_independent_wrong",
        "hard_unlinked_copies",
        "hard_genuine_rollback",
    ]
    print("\nBy story type (false stories: accepted/presented, lower is better; genuine: accepted/presented, higher is better)")
    short = {
        "hard_independent_wrong": "HARD:2 wrong",
        "hard_unlinked_copies": "HARD:copies",
        "hard_genuine_rollback": "HARD:rollback",
        "genuine_update": "genuine upd",
        "staging_leak": "staging leak",
    }
    print(f"{'system':38} " + " ".join(f"{short.get(k, k):>14}" for k in kinds))
    for name, r in results.items():
        bk = r["by_kind"]
        print(f"{name:38} " + " ".join(f"{(f'{bk[k][0]}/{bk[k][1]}' if k in bk else '-'):>14}" for k in kinds))

    print("\nOperating point: unverified reports needed to override a verified record (K)")
    sweep = {}
    for k in [1, 2, 3, 99]:
        c = score(test, memorymesh(Policy(min_independent_reports=k)))["counts"]
        sweep[k] = c
        label = str(k)
        print(
            f"  K={label:18} false accepted {pct(c['false_accepted'], c['false_presented']):>16}   "
            f"genuine accepted {pct(c['genuine_accepted'], c['genuine_presented']):>16}   "
            f"time accuracy {pct(c['time_correct'], c['time_questions']):>16}"
        )

    if args.e2e:
        ok = tot = 0
        for inc in test:
            known: list[str] = []
            for ev, gold in inc.stream:
                got, _ = extract(ev, use_llm=False, known_services=tuple(known))
                known += [c.entity for c in got if ev.kind in ("deploy_log", "runtime_probe") and c.entity not in known]
                for g in gold:
                    tot += 1
                    ok += any(
                        c.entity == g.entity
                        and c.attribute == g.attribute
                        and c.value == g.value
                        and c.env == g.env
                        and c.modality == g.modality
                        for c in got
                    )
        print(f"\nExtraction accuracy on held-out wording: {pct(ok, tot)} claims exactly right (service, version, env, planned/done)")

    print("\nRumour-forwarding stress test (30 incidents per point)...")
    curve = rumor_curve()
    for name, ys in curve.items():
        print(f"{name:38} " + " ".join(f"{y:.0%}".rjust(5) for y in ys))

    out = Path(__file__).resolve().parent.parent / "results"
    out.mkdir(exist_ok=True)
    saved = {name: {k: v for k, v in r.items() if k != "per_incident"} for name, r in results.items()}
    sweep = {k: {kk: vv for kk, vv in c.items()} for k, c in sweep.items()}
    (out / "results.json").write_text(
        json.dumps(
            {
                "n_incidents": len(test),
                "n_messages": n_ev,
                "systems": saved,
                "paired_vs_baselines": paired,
                "rumor_curve": curve,
                "k_sweep": sweep,
                "e2e_extractor": e2e_note,
                "eval_seconds": round(elapsed, 2),
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    _plot(curve, out / "rumor_curve.png")
    print(f"\nSaved results/results.json and results/rumor_curve.png  (scoring took {elapsed:.1f}s)")


def _plot(curve: dict, path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150, facecolor="#0e1117")
    ax.set_facecolor("#0e1117")
    styles = {
        "latest message wins": ("#d1495b", "-", "o"),
        "prefer deploy logs": ("#edae49", "--", "s"),
        "Kivaro (full)": ("#00798c", "-", "D"),
        "  - no provenance": ("#8a8a8a", ":", "^"),
    }
    xs = list(range(len(next(iter(curve.values())))))
    for name, (col, ls, mk) in styles.items():
        ax.plot(
            xs,
            [100 * y for y in curve[name]],
            color=col,
            linestyle=ls,
            marker=mk,
            ms=4,
            lw=2,
            label={
                "latest message wins": "Latest-message memory",
                "prefer deploy logs": "Deploy-records-only memory",
                "Kivaro (full)": "Kivaro",
                "  - no provenance": "Kivaro without copy tracking",
            }[name],
        )
    ax.set_xlabel("Times a wrong rumour is forwarded")
    ax.set_ylabel("Rumour accepted as truth (%)")
    ax.set_ylim(-5, 105)
    ax.set_title("A rumour forwarded N times is still one source")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)


if __name__ == "__main__":
    main()
