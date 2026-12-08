"""Import a small UTC evidence export and produce a portable incident handoff."""

import csv
import io
import re
from datetime import datetime

from .engine import VERIFIED_KINDS, Answer, Evidence, Memory
from .extract import extract, learn
from .resolve import display_component

COLUMNS = ["id", "arrival", "source", "kind", "text", "forwarded_from"]


def parse_csv(data: bytes) -> list[Evidence]:
    if len(data) > 1024 * 1024:
        raise ValueError("Use a CSV file smaller than 1 MiB.")
    try:
        contents = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Save the CSV using UTF-8 encoding.") from exc
    reader = csv.DictReader(io.StringIO(contents, newline=""), strict=True)
    required = set(COLUMNS[:-1])
    events = {}
    try:
        headers = reader.fieldnames or []
        missing = required.difference(headers)
        if missing:
            raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}.")
        if len(headers) != len(set(headers)):
            raise ValueError("Give each CSV column a unique name.")
        for row in reader:
            if len(events) >= 250:
                raise ValueError("Import up to 250 evidence records per review.")
            if None in row or any(not (row[key] or "").strip() for key in required):
                raise ValueError(f"Line {reader.line_num}: check the required fields and quote text containing commas.")
            eid = row["id"].strip()
            if eid in events or not re.fullmatch(r"[\w.-]{1,80}", eid):
                raise ValueError(f"Line {reader.line_num}: use a unique ID of 1–80 letters, digits, dots, dashes or underscores.")
            kind = row["kind"].strip()
            if kind not in {"chat", "plan", "doc"} | VERIFIED_KINDS:
                raise ValueError(f"{eid}: kind must be chat, plan, doc, deploy_log, runtime_probe or flag_change.")
            try:
                arrival = datetime.strptime(row["arrival"].strip(), "%Y-%m-%d %H:%M")
            except ValueError as exc:
                raise ValueError(f"{eid}: use YYYY-MM-DD HH:MM in UTC for arrival.") from exc
            parent = (row.get("forwarded_from") or "").strip() or None
            events[eid] = Evidence(eid, row["text"].strip(), row["source"].strip(), kind, arrival, parent)
    except csv.Error as exc:
        raise ValueError(f"Line {reader.line_num}: invalid CSV ({exc}).") from exc
    if not events:
        raise ValueError("Add at least one evidence record below the header.")
    return list(events.values())


def build_review(events: list[Evidence]) -> Memory:
    memory = Memory()
    services: set[str] = set()
    flags: list[tuple[str, str]] = []
    # Stable sorting preserves the file order for messages in the same minute.
    for ev in sorted(events, key=lambda e: e.arrival):
        if ev.forwarded_from and ev.forwarded_from not in memory.evidence:
            raise ValueError(
                f"{ev.id}: include {ev.forwarded_from} before its forward in arrival order. For equal times, put the original row first."
            )
        claims, _ = extract(ev, use_llm=False, known_services=tuple(sorted(services)), known_flags=tuple(flags))
        if ev.kind in VERIFIED_KINDS:
            if not claims or any(c.env is None for c in claims):
                raise ValueError(
                    f"{ev.id}: expected a machine record with a service, a known environment, at least one component version and a valid event time."
                )
            if any(c.event_time > ev.arrival for c in claims):
                raise ValueError(f"{ev.id}: the event happened after its arrival. Use the full UTC date for an earlier day's event.")
        memory.add(ev, claims)
        services.update(c.entity for c in claims)
        learn(ev, claims, [], flags)
    return memory


def read_evidence(data: bytes) -> Memory:
    return build_review(parse_csv(data))


def export_csv(events: list[Evidence]) -> str:
    out = io.StringIO(newline="")
    writer = csv.writer(out)
    writer.writerow(COLUMNS)
    for ev in events:
        writer.writerow([ev.id, ev.arrival.strftime("%Y-%m-%d %H:%M"), ev.source, ev.kind, ev.text, ev.forwarded_from or ""])
    return out.getvalue()


def handoff(memory: Memory, service: str, env: str, at: datetime, *, utc: bool = True, attribute: str = "python_version") -> str:
    zone = " UTC" if utc else ""
    latest = max(ev.arrival for ev in memory.evidence.values())
    lines = [
        f"# Kivaro report · {service} / {env} · {display_component(attribute)}",
        "",
        f"Incident time: {at:%Y-%m-%d %H:%M}{zone}",
        f"Evidence received through: {latest:%Y-%m-%d %H:%M}{zone}",
    ]
    if at > latest:
        lines.append("The incident falls after the last available record. The assessment carries the last observation forward.")
    name = display_component(attribute)

    def add_answer(title: str, answer: Answer):
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                f"{name} {answer.value or 'unknown'} · {answer.status} · confidence {answer.confidence}",
                "",
                answer.explanation,
            ]
        )
        ids = dict.fromkeys([c.evidence_id for c in answer.support] + [eid for group in answer.conflicts for eid in group["evidence"]])
        for eid in ids:
            ev = memory.evidence[eid]
            lines.append(f"- [{eid}] {ev.source} · received {ev.arrival:%Y-%m-%d %H:%M}{zone} · {ev.text}")

    query = (service, attribute, env)
    add_answer("Evidence available at the incident", memory.value_at(*query, at=at, known_at=at))
    add_answer("Retrospective assessment", memory.value_at(*query, at=at))
    lines.extend(
        [
            "",
            "## Resolution settings",
            "",
            f"Independent reports required to override a machine record: {memory.policy.min_independent_reports}.",
        ]
    )
    for label, enabled in [
        ("Forward tracking", memory.policy.use_provenance),
        ("Event time", memory.policy.use_event_time),
        ("Environment scope", memory.policy.use_scope),
    ]:
        lines.append(f"- {label}: {'on' if enabled else 'off'}")
    return "\n".join(lines) + "\n"
