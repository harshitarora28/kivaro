"""Workspace: record any evidence and inspect how the memory resolves it."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.navigation.page import StreamlitPage

from .ask import STATUS_TEXT
from .engine import VERIFIED_KINDS, Evidence, Memory, Policy
from .evidence_ui import KIND_LABELS, answer_card, describe, record_caption
from .investigate_ui import show_investigator
from .resolve import VOCAB, display_component, display_environment, display_fact
from .review import handoff, parse_csv
from .sandbox import Sandbox, board, claims_of, flag_record, machine_record
from .scenario import Scenario

DECISION = {
    "new": "First record of this change",
    "replace": "Updates the earlier value",
    "corroborate": "Supports the earlier record",
    "historical": "Added to the earlier timeline",
    "coexist": "Applies to a different place",
    "planned": "A plan for later",
    "duplicate_forward": "Copy of an earlier message",
    "disputed": "Kept as a conflicting report",
    "unresolved_scope": "Does not say where the change happened",
    "unresolved": "Needs clarification",
    "no_claim": "No supported change found",
}
KINDS = {"chat": "Chat message", "plan": "Plan", "doc": "Document"}
RECORDING_TIME = "14:05"


def load_workspace(memory: Memory, name: str, *, at: datetime | None = None) -> None:
    rows = list(memory.evidence.values())
    if not rows:
        raise ValueError("Import evidence before opening the Workspace.")
    at = at or max(record.arrival for record in rows)
    st.session_state.sandbox = Sandbox(rows=rows)
    st.session_state.sandbox_day = at.replace(hour=0, minute=0, second=0, microsecond=0)
    st.session_state.workspace_import_name = name
    st.session_state.workspace_import_time = at.strftime("%Y-%m-%d %H:%M")
    for key in ("sandbox_last", "workspace_recording_time", "tt_svc", "tt_attr", "tt_env", "tt_at", "investigation_result_workspace"):
        st.session_state.pop(key, None)


def _clear_import() -> None:
    st.session_state.pop("workspace_import_name", None)
    st.session_state.pop("workspace_import_time", None)


def _sb() -> Sandbox:
    if "sandbox" not in st.session_state:
        st.session_state.sandbox = Sandbox()
    return st.session_state.sandbox


def _day() -> datetime:
    if "sandbox_day" not in st.session_state:
        st.session_state.sandbox_day = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    return st.session_state.sandbox_day


def _hhmm(s: str) -> datetime:
    h, m = s.strip().split(":")
    return _day().replace(hour=int(h), minute=int(m))


def _next_time(sb: Sandbox) -> str:
    return f"{max(r.arrival for r in sb.rows) + timedelta(minutes=1):%H:%M}" if sb.rows else "09:00"


def _add(sb: Sandbox, text: str, source: str, kind: str, arrival: str, fwd: str) -> None:
    try:
        arr = _hhmm(arrival)
    except ValueError:
        st.session_state.sandbox_error = "Enter the time as HH:MM."
        return
    if not text.strip() or not source.strip():
        st.session_state.sandbox_error = "Enter a message and its author."
        return
    eid = sb.next_id()
    try:
        sb.add(Evidence(eid, text.strip(), source.strip(), kind, arr, fwd or None))
    except ValueError as e:
        st.session_state.sandbox_error = str(e)
        return
    st.session_state.sandbox_last = eid


def show_sandbox(scenarios: dict[str, Scenario], import_page: StreamlitPage, recording_csv: Path) -> None:
    sb = _sb()
    intro, controls = st.columns([4, 1], vertical_alignment="bottom")
    intro.title("Incident review")
    intro.write("Check which changes were active when a problem began, and see the records behind each answer.")

    with controls.popover("Workspace settings", icon=":material/tune:", width="stretch"):
        example = st.selectbox("Example incident", list(scenarios), format_func=lambda key: scenarios[key].title)
        load, clear = st.columns(2)
        if load.button("Load example"):
            scenario = scenarios[example]
            sb = Sandbox(rows=[record for record, _ in scenario.stream()])
            st.session_state.sandbox = sb
            st.session_state.sandbox_day = scenario.date
            st.session_state.pop("sandbox_last", None)
            st.session_state.pop("workspace_recording_time", None)
            st.session_state.pop("tt_at", None)
            _clear_import()
        if clear.button("Clear workspace", disabled=not sb.rows):
            st.session_state.sandbox = Sandbox()
            st.session_state.pop("sandbox_day", None)
            st.session_state.pop("sandbox_last", None)
            st.session_state.pop("workspace_recording_time", None)
            st.session_state.pop("tt_at", None)
            _clear_import()
            st.rerun()
        st.caption("Workspace entries last for this session.")
        policy = Policy(
            use_provenance=st.toggle("Track forwarded copies", value=True, key="sb_prov"),
            use_event_time=st.toggle("Order by effective time", value=True, key="sb_time"),
            use_scope=st.toggle("Separate environments", value=True, key="sb_scope"),
            min_independent_reports=st.number_input("Reports needed to override a record", 1, 5, 2, key="sb_k"),
        )

    memory = sb.build(policy, use_llm=False)
    _overview(memory, import_page)
    incident_time = st.session_state.get("workspace_recording_time") or st.session_state.get("workspace_import_time")
    if name := st.session_state.get("workspace_import_name"):
        st.caption(f"Records loaded · {name} · times shown in UTC")
    if incident_time:
        _results(sb, memory, incident_time, utc=True)
    entry_col, recent_col = st.columns([1.45, 1], gap="medium")
    with entry_col.container(border=True, key="evidence_entry"):
        _entry(sb)
    with recent_col.container(border=True, key="recent_evidence"):
        _recent_evidence(memory, recording_csv)
    if not incident_time:
        _results(sb, memory)


def _overview(memory: Memory, import_page: StreamlitPage) -> None:
    disputes = {decision.evidence_id for decision in memory.decisions if decision.action == "disputed"}
    with st.container(border=True, key="workspace_overview"):
        detail, action = st.columns([4, 1.4], vertical_alignment="center")
        if not memory.evidence:
            detail.markdown("**Start with a source record**")
            detail.write("Add a deploy or flag change here, or import a Slack channel export or evidence CSV.")
        elif disputes:
            detail.markdown(f"**{len(disputes)} {'record needs' if len(disputes) == 1 else 'records need'} a closer look**")
            detail.write("Some records disagree. Open Source records to see how each was used.")
        else:
            last_received = max(record.arrival for record in memory.evidence.values())
            detail.markdown("**Your records are ready**")
            detail.write(
                f"Latest record received at {last_received:%H:%M}. Open What happened? to compare what the team knew with later findings."
            )
        action.page_link(import_page, label="Import evidence", icon=":material/arrow_forward:", icon_position="right", width="stretch")

    metrics = (
        ("Records reviewed", len(memory.evidence)),
        ("Systems covered", len({service for service, _ in memory.entities()})),
        ("System records", sum(record.kind in VERIFIED_KINDS and not record.forwarded_from for record in memory.evidence.values())),
        ("Forwarded messages", sum(record.forwarded_from is not None for record in memory.evidence.values())),
    )
    with st.container(key="workspace_metrics"):
        for column, (label, value) in zip(st.columns(len(metrics)), metrics, strict=True):
            column.metric(label, value, border=True)


def _entry(sb: Sandbox) -> None:
    st.subheader("Add evidence")
    if error := st.session_state.pop("sandbox_error", None):
        st.error(error)
    entry = st.radio(
        "Record type", ["Software update", "Message", "Feature switch"], horizontal=True, key="sb_entry", label_visibility="collapsed"
    )
    if entry == "Feature switch":
        _flag_form(sb)
    elif entry == "Message":
        _message_form(sb)
    else:
        _record_form(sb)


def _recent_evidence(memory: Memory, recording_csv: Path) -> None:
    st.subheader("Recent evidence")
    if not memory.evidence:
        st.caption("No evidence has been recorded in this session.")
        data = recording_csv.read_bytes()
        if st.button("Load recording case", icon=":material/play_circle:"):
            rows = parse_csv(data)
            st.session_state.sandbox = Sandbox(rows=rows)
            st.session_state.sandbox_day = rows[0].arrival.replace(hour=0, minute=0)
            st.session_state.workspace_recording_time = RECORDING_TIME
            st.session_state.pop("sandbox_last", None)
            st.session_state.pop("tt_at", None)
            _clear_import()
            st.rerun()
        st.download_button("Download case CSV", data, recording_csv.name, "text/csv")
        return
    decisions = {}
    for decision in memory.decisions:
        decisions.setdefault(decision.evidence_id, decision)
    recent = sorted(reversed(list(memory.evidence.values())), key=lambda record: record.arrival, reverse=True)[:4]
    for record in recent:
        decision = decisions.get(record.id)
        label = DECISION.get(decision.action, decision.action) if decision else KIND_LABELS.get(record.kind, record.kind)
        with st.expander(f"{record.arrival:%H:%M} · {label}", expanded=record.id == st.session_state.get("sandbox_last")):
            st.caption(record_caption(record))
            st.text(describe(record))
            if decision:
                st.caption(decision.reason)


def _message_form(sb: Sandbox) -> None:
    with st.form("sb_msg", clear_on_submit=True, border=False):
        text = st.text_input("Message", placeholder="Paste the original message")
        author, kind_column = st.columns(2)
        received, parent = st.columns(2)
        source = author.text_input("Author")
        kind = kind_column.selectbox("Type", list(KINDS), format_func=KINDS.get)
        arrival = received.text_input("Received at", value=_next_time(sb))
        forwarded = parent.selectbox(
            "Forwarded from", ["", *[r.id for r in sb.rows]], format_func=lambda value: value or "Original message"
        )
        if st.form_submit_button("Record message", type="primary"):
            _add(sb, text, source, kind, arrival, forwarded)
            st.rerun()


def _flag_form(sb: Sandbox) -> None:
    with st.form("sb_flag", border=False):
        f1, f2 = st.columns(2)
        f3, f4 = st.columns(2)
        service = f1.text_input("Affected system", value="orders")
        env = f2.selectbox(
            "Where", sorted(VOCAB.environments, key=lambda e: (e != "prod", e)), format_func=display_environment, key="sb_flag_env"
        )
        flag = f3.text_input("Feature name", value="fast_refunds")
        state = f4.selectbox("Switched", ["on", "off"])
        g1, g2 = st.columns(2)
        event = g1.text_input("Changed at", value=_next_time(sb), key="sb_flag_eff")
        rarr = g2.text_input("Record received at", value=_next_time(sb), key="sb_flag_arr")
        if st.form_submit_button("Add feature switch", type="primary"):
            if not service.strip() or not flag.strip():
                st.session_state.sandbox_error = "Enter the affected system and feature name."
            else:
                _add(sb, flag_record(service, env, flag, state, event.strip()), "flag-service", "flag_change", rarr, "")
            st.rerun()


def _record_form(sb: Sandbox) -> None:
    with st.form("sb_rec", border=False):
        r1, r2 = st.columns(2)
        r3, r4 = st.columns(2)
        rkind = r1.selectbox(
            "Source",
            ["deploy_log", "runtime_probe"],
            format_func={"deploy_log": "Software release log", "runtime_probe": "Observed on the system"}.get,
        )
        service = r2.text_input("Affected system", value="orders")
        env = r3.selectbox("Where", sorted(VOCAB.environments, key=lambda e: (e != "prod", e)), format_func=display_environment)
        comp = r4.selectbox(
            "Software",
            sorted(VOCAB.components),
            index=sorted(VOCAB.components).index("node"),
            format_func=lambda c: display_component(f"{c}_version"),
        )
        r5, r6, r7 = st.columns(3)
        version = r5.text_input("Version", value="18.19")
        event = r6.text_input(
            "Changed at", value=_next_time(sb), help="When the change happened. This can be earlier than when its record arrived."
        )
        rarr = r7.text_input("Record received at", value=_next_time(sb))
        if st.form_submit_button("Add software update", type="primary"):
            if not version.strip() or not service.strip():
                st.session_state.sandbox_error = "Enter the affected system and software version."
            else:
                src = "deploy-pipeline" if rkind == "deploy_log" else "runtime-probe"
                _add(sb, machine_record(rkind, service, env, comp, version.strip(), event.strip()), src, rkind, rarr, "")
            st.rerun()


def _results(sb: Sandbox, m: Memory, incident_time: str | None = None, *, utc: bool = False) -> None:
    if not sb.rows:
        return

    now = max(r.arrival for r in sb.rows)
    query_time = incident_time or f"{now:%H:%M}"
    if incident_time:
        st.caption(f"Problem started at · {incident_time} UTC")

    query, current, records, investigate = st.tabs(["What happened?", "Latest status", "Source records", "Ask the agent"])
    with query:
        _point_in_time(m, query_time, utc=utc)
    with current:
        st.subheader(f"Latest status · {now:%H:%M}")
        rows = board(m, at=now)
        if rows:
            df = pd.DataFrame(rows)
            df["Status"] = [STATUS_TEXT.get(s.replace(" ", "_"), s) for s in df["Status"]]
            df["Environment"] = df["Environment"].map(display_environment)
            df = df.rename(
                columns={
                    "Service": "System",
                    "Component": "What changed",
                    "Environment": "Where",
                    "Believed version": "Value",
                    "Why": "Why",
                }
            ).drop(columns=["Disagreeing sources"])
            st.dataframe(df, hide_index=True, width="stretch", column_config={"Why": st.column_config.TextColumn(width="large")})
        else:
            st.caption("No current values yet.")
    with records:
        _evidence_table(sb, m)
    with investigate:
        when = st.session_state.get("tt_at", query_time)
        service = st.session_state.get("tt_svc")
        attribute = st.session_state.get("tt_attr")
        env = st.session_state.get("tt_env")
        scope = f" for {service} in {display_environment(env)} ({display_fact(attribute)})" if service and attribute and env else ""
        question = f"At {when}, what was active{scope}, and what could the team have known then?"
        show_investigator(m, "workspace", question)


def _point_in_time(m: Memory, query_time: str, *, utc: bool) -> None:
    keys = m.entities()
    if keys:
        st.subheader("When did the problem start?")
        q1, q2, q3, q4 = st.columns(4)
        svc = q1.selectbox("Affected system", sorted({e for e, _ in keys}), key="tt_svc")
        attr = q2.selectbox("What to check", sorted(a for e, a in keys if e == svc), format_func=display_fact, key="tt_attr")
        envs = sorted({c.env for c in m.claims_for(svc, attr) if c.env}, key=lambda e: (e != "prod", e)) or ["prod"]
        env = q3.selectbox("Where", envs, format_func=display_environment, key="tt_env")
        when = q4.text_input(
            "Problem started at", value=query_time, key="tt_at", help="Use UTC. Enter HH:MM, or YYYY-MM-DD HH:MM for another date."
        )
        try:
            at = datetime.strptime(when.strip(), "%Y-%m-%d %H:%M") if " " in when.strip() else _hhmm(when)
        except ValueError:
            st.error("Enter HH:MM or YYYY-MM-DD HH:MM.")
            at = None
        if at is not None:
            retro = m.value_at(svc, attr, env, at=at)
            known = m.value_at(svc, attr, env, at=at, known_at=at)
            t1, t2 = st.columns(2)
            with t1:
                answer_card(f"What the team knew at {at:%H:%M}", known, m, show_records=True)
            with t2:
                answer_card("What later records revealed", retro, m, show_records=True)
            st.caption(
                "The first answer uses records available when the problem began. The second also includes records that arrived later."
            )
            st.download_button(
                "Download incident report",
                handoff(m, svc, env, at, utc=utc, attribute=attr),
                f"{svc}-{env}-incident-report.md",
                "text/markdown",
            )
    else:
        st.caption("No tracked facts yet.")


def _evidence_table(sb: Sandbox, m: Memory) -> None:
    first = {}
    for d in m.decisions:
        first.setdefault(d.evidence_id, d)
    log = []
    for ev in sorted(m.evidence.values(), key=lambda e: e.arrival):
        cl = claims_of(m, ev.id)
        log.append(
            {
                "Received": f"{ev.arrival:%H:%M}",
                "ID": ev.id,
                "Source": ev.source,
                "Message": describe(ev),
                "Forwarded from": ev.forwarded_from or "",
                "What it says": "; ".join(
                    f"{c.entity} · {display_fact(c.attribute)} · {c.value} · {display_environment(c.env) if c.env else 'location not stated'}"
                    for c in cl
                )
                or "—",
                "How it was used": DECISION.get(first[ev.id].action, first[ev.id].action) if ev.id in first else "",
            }
        )
    st.dataframe(pd.DataFrame(log), hide_index=True, width="stretch", column_config={"Message": st.column_config.TextColumn(width="large")})
    if st.button("Undo last"):
        sb.rows.pop()
        st.session_state.pop("sandbox_last", None)
        st.rerun()
