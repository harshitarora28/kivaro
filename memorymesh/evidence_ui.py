"""Shared evidence and answer displays."""

import streamlit as st

from .ask import STATUS_TEXT
from .engine import Answer, Evidence, Memory
from .extract import MACHINE_KINDS, parse_machine_record
from .resolve import attribute_for, display_component, display_environment, display_fact, normalize_component

KIND_LABELS = {
    "deploy_log": "Deploy record",
    "runtime_probe": "Runtime observation",
    "flag_change": "Flag audit record",
    "chat": "Chat",
    "plan": "Plan",
    "doc": "Document",
}


def describe(record: Evidence) -> str:
    if record.kind not in MACHINE_KINDS or not (parsed := parse_machine_record(record.text)) or not parsed[1]:
        return record.text
    first = parsed[1][0]
    if record.kind == "flag_change":
        return f"Switched the {display_fact(first.component).lower()} {first.value} for {first.service} in {display_environment(first.environment).lower()} at {first.event_time}."
    action = "Updated to" if record.kind == "deploy_log" else "Observed"
    values = [
        f"{display_component(attribute_for(normalize_component(claim.component) or claim.component))} {claim.value}" for claim in parsed[1]
    ]
    return f"{action} {', '.join(values)} for {first.service} in {display_environment(first.environment).lower()} at {first.event_time}."


def record_caption(record: Evidence) -> str:
    return f"{record.id} · {record.source} · received {record.arrival:%H:%M}"


def answer_card(label: str, answer: Answer, memory: Memory, *, show_records: bool = False) -> None:
    with st.container(border=True):
        st.metric(label, answer.value or "Unknown")
        status = STATUS_TEXT.get(answer.status, answer.status.replace("_", " ").capitalize())
        st.caption(f"{status} · evidence strength: {answer.confidence}" if answer.confidence != "none" else status)
        if answer.support:
            st.caption(record_caption(memory.evidence[answer.support[0].evidence_id]))
        if show_records:
            with st.expander("See supporting records"):
                st.write(answer.explanation)
                support = {claim.evidence_id: "Supporting record" for claim in answer.support}
                conflicts = {eid: "Conflicting record" for group in answer.conflicts for eid in group["evidence"]}
                for eid, role in (support | conflicts).items():
                    record = memory.evidence[eid]
                    st.caption(f"{role} · {record_caption(record)}")
                    st.code(record.text, language=None, wrap_lines=True)
