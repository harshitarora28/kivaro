"""Benchmark figures and resolution rules."""

import json
from pathlib import Path

import streamlit as st

SYSTEMS = {
    "Kivaro (full)": "Kivaro",
    "prefer deploy logs": "Prefer deploy logs",
    "latest message wins": "Latest message wins",
    "  - no provenance": "Without forward tracking",
    "  - no event time": "Without event time",
    "  - no env scope": "Without environment scope",
}
METRICS = {
    "Point-in-time accuracy": ("time_accuracy", "time_correct", "time_questions"),
    "Genuine updates accepted": ("genuine_rate", "genuine_accepted", "genuine_presented"),
    "False updates accepted": ("false_rate", "false_accepted", "false_presented"),
}


def _percentage(counts: dict, numerator: str, denominator: str) -> str:
    total = counts[denominator]
    return f"{counts[numerator] / total:.1%}" if total else "—"


def _comparison(systems: dict, keys: list[str]) -> list[dict]:
    rows = []
    for key in keys:
        result = systems[key]
        row = {"System": SYSTEMS[key]}
        for label, (metric, numerator, denominator) in METRICS.items():
            value = _percentage(result["counts"], numerator, denominator)
            interval = result.get("ci95", {}).get(metric)
            row[label] = f"{value}  [{interval[0]:.1%}, {interval[1]:.1%}]" if interval else value
        rows.append(row)
    return rows


def show_results(directory: Path) -> None:
    st.title("Evaluation")
    path = directory / "results.json"
    if not path.exists():
        st.warning("Run `python -m eval.run_eval --e2e` to generate the results.")
        return

    results = json.loads(path.read_text(encoding="utf-8"))
    systems = {key.replace("MemoryMesh", "Kivaro", 1): value for key, value in results["systems"].items()}
    counts = systems["Kivaro (full)"]["counts"]
    st.write(
        f"{results['n_incidents']} held-out generated incidents · {results['n_messages']:,} messages · {counts['time_questions']} time-specific questions"
    )

    for column, (label, (_, numerator, denominator)) in zip(st.columns(3), METRICS.items(), strict=True):
        with column.container(border=True):
            st.metric(label, _percentage(counts, numerator, denominator))
            st.caption(f"{counts[numerator]} / {counts[denominator]}")

    st.subheader("Baseline comparison")
    keys = list(SYSTEMS)
    st.dataframe(_comparison(systems, keys[:3]), hide_index=True, width="stretch")
    st.caption("95% confidence intervals resample whole incidents.")

    with st.expander("Which mechanisms mattered?"):
        st.dataframe(_comparison(systems, [keys[0], *keys[3:]]), hide_index=True, width="stretch")
        rumor_plot = directory / "rumor_curve.png"
        if rumor_plot.exists():
            st.image(str(rumor_plot), width=630)

    with st.expander("Threshold and extraction"):
        if "k_sweep" in results:
            st.dataframe(
                [
                    {"Reports required": int(k)} | {label: _percentage(record, n, d) for label, (_, n, d) in METRICS.items()}
                    for k, record in results["k_sweep"].items()
                ],
                hide_index=True,
                width="stretch",
            )
        bench_path = directory / "extraction_bench.json"
        if bench_path.exists():
            bench = json.loads(bench_path.read_text(encoding="utf-8"))
            st.dataframe(
                [
                    {
                        "Rule-based extraction": label,
                        "Messages": bench[key]["messages"],
                        "Exact match": _percentage(bench[key], "exact_match", "messages"),
                        "F1": f"{bench[key]['f1']:.2f}",
                    }
                    for key, label in [("rules/heldout_v2", "Component versions"), ("rules/heldout_flags", "Feature flags")]
                    if key in bench
                ],
                hide_index=True,
            )

    with st.expander("Known limitations"):
        st.markdown(
            "- Two independent people can repeat the same wrong value.\n"
            "- Forward tracking relies on a link to the original message.\n"
            "- A single report cannot override a machine record under the default policy.\n"
            "- The incident benchmark uses generated data. Confidence labels are qualitative."
        )


def show_method() -> None:
    st.title("How Kivaro works")
    st.write("Review a component version or flag state for a specific service, environment and time.")
    for title, explanation in [
        (
            "Effective time and arrival time",
            "Each record keeps both times. A delayed deploy log can revise a retrospective assessment while leaving the on-call view intact.",
        ),
        (
            "Environment scope",
            "Production, staging and other environments have separate histories. Unscoped reports stay outside scoped answers.",
        ),
        ("Source provenance", "Forwards trace back to the original record. Repeated messages from one author contribute one source."),
        (
            "Conflict resolution",
            "Machine records anchor the state. Two independent reports can override one under the default policy. Plans stay pending, and contradictory machine records at the same time are marked disputed.",
        ),
    ]:
        st.subheader(title)
        st.write(explanation)
    st.subheader("Natural-language questions")
    st.write(
        "The optional investigator chooses which memory queries to run and cites records by ID. The same resolution rules apply to direct lookups."
    )
