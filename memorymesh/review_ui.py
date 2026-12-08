"""Import and review incident evidence."""

import json
import sqlite3
from contextlib import suppress
from datetime import datetime
from pathlib import Path

import streamlit as st
from streamlit.navigation.page import StreamlitPage

from .case import import_events, load_case
from .engine import Memory
from .evidence_ui import answer_card
from .investigate_ui import show_investigator
from .resolve import VOCAB, display_component
from .review import build_review, export_csv, handoff, parse_csv
from .sandbox_ui import load_workspace
from .slack_export import read_slack_day


def show_review(example_path: Path, case: Path | None = None, *, workspace_page: StreamlitPage | None = None) -> None:
    st.title("Import evidence")
    st.write("Review a deploy export, runtime observation or Slack channel file.")
    st.caption(f"Saved case · {case.name}" if case else "Session review")
    has_evidence = case.exists() if case else "review_memory" in st.session_state
    upload_panel = "case_upload" if has_evidence else "first_upload"
    with st.expander("Evidence files", expanded=not has_evidence, key=upload_panel):
        imported = _upload_area(example_path, case)
    if imported and not has_evidence and workspace_page is None:
        st.rerun()
    if notice := st.session_state.pop("import_notice", None):
        st.caption(notice)

    if case and case.exists():
        try:
            memory = build_review(load_case(case))
        except (ValueError, sqlite3.Error, OSError) as error:
            st.error(f"Could not open the case: {error}")
            return
        name = case.name
    elif not case and "review_memory" in st.session_state:
        memory = st.session_state.review_memory
        name = st.session_state.review_name
    else:
        return
    if not memory.evidence:
        return

    if workspace_page and (imported or st.button("Open in Workspace", type="primary")):
        selected_time = st.session_state.get("review_time")
        at = None
        if selected_time:
            with suppress(ValueError):
                at = datetime.strptime(selected_time, "%Y-%m-%d %H:%M")
        load_workspace(memory, name, at=at)
        st.switch_page(workspace_page)

    st.subheader(name)
    with_claims = {claim.evidence_id for claim in memory.claims}
    st.caption(f"{len(memory.evidence)} records · {len(with_claims)} with tracked claims · UTC")
    assessment, records, history, investigate = st.tabs(["Assessment", "Evidence", "History", "Investigate"])
    with assessment:
        query = _assessment(memory)
    with records:
        _evidence(memory)
    with history:
        if query:
            _history(memory, *query)
        else:
            st.caption("Select a service and fact in Assessment.")
    with investigate:
        if query:
            service, attribute, env = query
            show_investigator(
                memory,
                "import",
                f"Compare {service} {env} {display_component(attribute)} at {st.session_state.review_time}.",
                allow_cloud=False,
            )
        else:
            st.caption("Import evidence with a tracked fact to investigate.")


def _upload_area(example_path: Path, case: Path | None) -> bool:
    upload = st.file_uploader(
        "Evidence file", type=["csv", "json"], help="UTF-8 CSV or one Slack channel's daily JSON export, up to 1 MiB."
    )
    slack_day = upload is not None and upload.name.lower().endswith(".json")
    channel = st.text_input("Slack channel name") if slack_day else ""
    action, example = st.columns([2, 3], vertical_alignment="center")
    submitted = action.button("Import and open Workspace", type="primary", disabled=upload is None)
    example.download_button("Example CSV", example_path.read_bytes(), "payments.csv", "text/csv")
    st.caption("CSV fields use UTC and include id, arrival, source, kind, text and forwarded_from. Slack imports original text posts.")
    if not submitted or upload is None:
        return False
    try:
        if slack_day:
            batch, skipped = read_slack_day(upload.getvalue(), channel.strip())
        else:
            batch, skipped = parse_csv(upload.getvalue()), 0
        if case:
            added, total = import_events(case, batch)
            notice = f"{added} new records saved · {total} in the case"
        else:
            st.session_state.review_memory = build_review(batch)
            st.session_state.review_name = upload.name
            st.session_state.pop("review_time", None)
            notice = f"Imported {len(batch)} records"
        if skipped:
            notice += f" · {skipped} unsupported Slack items skipped"
        st.session_state.import_notice = notice
        return True
    except (ValueError, sqlite3.Error, OSError) as error:
        st.error(str(error))
        return False


def _assessment(memory: Memory) -> tuple[str, str, str] | None:
    facts = memory.entities()
    if not facts:
        st.info("This file contains no recognized component versions or flag states.")
        return None

    latest = max(record.arrival for record in memory.evidence.values())
    st.session_state.setdefault("review_time", latest.strftime("%Y-%m-%d %H:%M"))
    service_col, fact_col, env_col, time_col = st.columns([1, 1, 1, 2])
    service = service_col.selectbox("Service", sorted({name for name, _ in facts}))
    attribute = fact_col.selectbox("Fact", sorted(fact for name, fact in facts if name == service), format_func=display_component)
    observed = {claim.env for claim in memory.claims_for(service, attribute) if claim.env}
    env = env_col.selectbox(
        "Environment", sorted(set(VOCAB.environments) | observed, key=lambda name: (name not in observed, name != "prod", name))
    )
    time_text = time_col.text_input("Incident time (UTC)", key="review_time")
    try:
        at = datetime.strptime(time_text, "%Y-%m-%d %H:%M")
    except ValueError:
        st.error("Use YYYY-MM-DD HH:MM for the incident time.")
        return service, attribute, env

    if at > latest:
        st.info(f"This assessment carries the last record, received at {latest:%Y-%m-%d %H:%M} UTC, forward to the incident time.")
    left, right = st.columns(2)
    with left:
        answer_card(f"Known at {at:%H:%M} UTC", memory.value_at(service, attribute, env, at=at, known_at=at), memory, show_records=True)
    with right:
        answer_card("With later evidence", memory.value_at(service, attribute, env, at=at), memory, show_records=True)
    st.download_button(
        "Download handoff",
        handoff(memory, service, env, at, attribute=attribute),
        f"{service}-{env}-{attribute}-handoff.md",
        "text/markdown",
    )
    return service, attribute, env


def _evidence(memory: Memory) -> None:
    rows = []
    for decision in memory.decisions:
        record = memory.evidence[decision.evidence_id]
        rows.append(
            {
                "ID": record.id,
                "Received (UTC)": f"{record.arrival:%Y-%m-%d %H:%M}",
                "Author": record.source,
                "Message": record.text,
                "Forwarded from": record.forwarded_from or "",
                "Decision": decision.reason,
            }
        )
    st.dataframe(rows, hide_index=True, width="stretch", column_config={"Message": st.column_config.TextColumn(width="large")})
    st.download_button("Export evidence CSV", export_csv(list(memory.evidence.values())), "incident-evidence.csv", "text/csv")
    forwards = [record.id for record in memory.evidence.values() if record.forwarded_from]
    if forwards:
        selected = st.selectbox("Trace a forwarded record", forwards)
        graph = ["digraph {", "rankdir=LR; node [shape=box,style=rounded];"]
        while selected:
            record = memory.evidence[selected]
            label = json.dumps(f"{record.id} · {record.source}\n{record.kind} · {record.arrival:%H:%M} UTC")
            graph.append(f"{json.dumps(selected)} [label={label}];")
            if record.forwarded_from:
                graph.append(f'{json.dumps(selected)} -> {json.dumps(record.forwarded_from)} [label="copies"];')
            selected = record.forwarded_from
        st.graphviz_chart("\n".join([*graph, "}"]))


def _history(memory: Memory, service: str, attribute: str, env: str) -> None:
    history = memory.history(service, attribute, env)
    if not history:
        st.caption("No machine records for this service and environment.")
        return
    st.dataframe(
        [
            {
                display_component(attribute): row["value"],
                "From (UTC)": row["valid_from"],
                "Until (UTC)": row["valid_to"],
                "Evidence": row["evidence"],
            }
            for row in history
        ],
        hide_index=True,
        width="stretch",
    )
