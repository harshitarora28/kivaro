"""Replay the evidence as it arrived."""

import streamlit as st

from .engine import Memory
from .evidence_ui import KIND_LABELS, answer_card, describe, record_caption
from .investigate_ui import show_investigator
from .scenario import Scenario


def _advance(key: str, offset: int) -> None:
    st.session_state[key] += offset


def _received_records(memory: Memory, record_ids: list[str]) -> None:
    if not record_ids:
        st.caption("No records arrived at this checkpoint.")
        return
    for record_id in record_ids:
        record = memory.evidence[record_id]
        origin = f" · forwarded from {record.forwarded_from}" if record.forwarded_from else ""
        st.caption(f"{record_caption(record)} · {KIND_LABELS.get(record.kind, record.kind)}{origin}")
        st.write(describe(record))


def show_guided(scenario: Scenario) -> None:
    key = f"guided_step_{scenario.id}"
    st.session_state.setdefault(key, 0)
    st.title(scenario.title)
    st.markdown(scenario.intro)
    st.caption(f"{scenario.service} / {scenario.environment} · {scenario.component_name} · Incident at {scenario.incident:%H:%M}")

    checkpoint, back, forward = st.columns([4, 1, 1], vertical_alignment="bottom")
    labels = [step.time for step in scenario.steps] + ["Summary"]
    selected = checkpoint.selectbox("Replay checkpoint", list(range(len(labels))), format_func=labels.__getitem__, key=key)
    back.button("Previous", disabled=selected == 0, on_click=_advance, args=(key, -1), key=f"prev_{key}", width="stretch")
    forward.button(
        "Next", type="primary", disabled=selected == len(labels) - 1, on_click=_advance, args=(key, 1), key=f"next_{key}", width="stretch"
    )
    if selected == len(scenario.steps):
        _summary(scenario)
        return

    step = scenario.steps[selected]
    clock = scenario.time(step.time)
    memory = scenario.memory(until=clock)
    overrides = {}
    change = scenario.counterfactual
    if change and change["evidence"] in step.evidence:
        with st.popover("Try a different deploy time"):
            actual_time = next(c.event_time for c in memory.claims if c.evidence_id == change["evidence"])
            actual_label = actual_time.strftime("%H:%M")
            options = sorted({actual_label, *change["options"]})
            event_time = st.selectbox("Effective time", options, index=options.index(actual_label), key=f"effective_{key}")
            if event_time != actual_label:
                overrides = {change["evidence"]: event_time}
        if overrides:
            memory = scenario.memory(until=clock, event_time_overrides=overrides)
            st.caption(f"What-if · deploy effective at {event_time}, record still received at {clock:%H:%M}.")

    st.subheader("Production at the incident" if scenario.environment == "prod" else "At the incident")
    incident = scenario.incident
    scope = (scenario.service, scenario.attribute, scenario.environment)
    known = memory.value_at(*scope, at=incident, known_at=min(incident, clock))
    retrospective = memory.value_at(*scope, at=incident)
    left, right = st.columns(2)
    with left:
        answer_card(f"Known at {incident:%H:%M}" if clock >= incident else f"Known by {clock:%H:%M}", known, memory)
    with right:
        answer_card(f"With evidence through {clock:%H:%M}", retrospective, memory)

    st.subheader(step.title if not overrides else "The delayed production deploy")
    if not overrides:
        st.write(step.narration)
    else:
        st.write("The assessment uses the adjusted effective time. The record is still absent from what on-call knew at the incident.")
    with st.expander("Evidence at this checkpoint", expanded=bool(step.evidence)):
        _received_records(memory, step.evidence)

    with st.expander("Latest-message comparison"):
        at = scenario.incident if step.at_incident else clock
        resolved = memory.value_at(*scope, at=at)
        baseline, record = scenario.naive_answer(clock, event_time_overrides=overrides)
        a, b = st.columns(2)
        a.metric("Kivaro", resolved.value or "Unknown")
        b.metric("Latest message", baseline or "Unknown")
        if record:
            b.caption(record_caption(record))
        st.caption(f"Comparison at {at:%H:%M}" + (f" · scenario ground truth {scenario.truth_at(at)}" if not overrides else ""))

    _investigate(scenario, memory)


def _summary(scenario: Scenario) -> None:
    st.subheader("Scenario outcome")
    left, right = st.columns(2)
    memory_correct = sum(step.expect.get("memorymesh") == "correct" for step in scenario.steps)
    baseline_correct = sum(step.expect.get("naive") == "correct" for step in scenario.steps)
    left.metric("Kivaro", f"{memory_correct} / {len(scenario.steps)}")
    right.metric("Latest message", f"{baseline_correct} / {len(scenario.steps)}")
    st.markdown(scenario.summary)
    _investigate(scenario, scenario.memory())


def _investigate(scenario: Scenario, memory: Memory) -> None:
    question = f"What was in effect for {scenario.service} {scenario.environment} {scenario.component_name} at {scenario.incident:%H:%M}?"
    show_investigator(memory, f"guided_{scenario.id}", question)
