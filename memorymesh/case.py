"""Maintain a private, local SQLite incident case from source evidence exports."""

import argparse
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from .engine import Evidence
from .resolve import VOCAB, attribute_for, normalize_component
from .review import build_review, export_csv, handoff, parse_csv
from .slack_export import read_slack_day


def stored_events(db: sqlite3.Connection) -> list[Evidence]:
    rows = db.execute("SELECT id, text, source, kind, arrival, parent FROM case_evidence ORDER BY arrival, rowid")
    return [Evidence(eid, text, source, kind, datetime.fromisoformat(arrival), parent) for eid, text, source, kind, arrival, parent in rows]


def import_events(case: Path, batch: list[Evidence]) -> tuple[int, int]:
    with closing(sqlite3.connect(case)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS case_evidence (
            id TEXT PRIMARY KEY, text TEXT NOT NULL, source TEXT NOT NULL,
            kind TEXT NOT NULL, arrival TEXT NOT NULL, parent TEXT)""")
        existing = stored_events(db)
        by_id = {ev.id: ev for ev in existing}
        additions = []
        for ev in batch:
            if ev.id not in by_id:
                additions.append(ev)
            elif ev != by_id[ev.id]:
                raise ValueError(f"{ev.id}: this ID already belongs to a different record. The batch was not imported.")
        if additions:
            if len(existing) + len(additions) > 250:
                raise ValueError("A case holds up to 250 records. Open a separate case for another incident.")
            build_review(existing + additions)
            db.executemany(
                "INSERT INTO case_evidence (id,text,source,kind,arrival,parent) VALUES (?,?,?,?,?,?)",
                [(e.id, e.text, e.source, e.kind, e.arrival.isoformat(), e.forwarded_from) for e in additions],
            )
        return len(additions), len(existing) + len(additions)


def import_batch(case: Path, data: bytes) -> tuple[int, int]:
    return import_events(case, parse_csv(data))


def load_case(case: Path) -> list[Evidence]:
    if case.is_file() and case.stat().st_size == 0:
        return []
    with closing(sqlite3.connect(case.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return stored_events(db)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, help="Path to the local SQLite case file")
    commands = parser.add_subparsers(dest="action", required=True)
    ingest = commands.add_parser("import", help="Append CSV records or one Slack channel day file")
    ingest.add_argument("file", type=Path)
    ingest.add_argument("--channel", help="Stable channel ID or folder name for a Slack JSON export")
    report = commands.add_parser("report", help="Produce a cited Markdown handoff")
    report.add_argument("--service", required=True)
    report.add_argument("--env", required=True, choices=sorted(VOCAB.environments))
    report.add_argument("--component", default="python", help="Component whose version to assess (default: python)")
    report.add_argument("--at", required=True, help="Incident time in UTC, YYYY-MM-DD HH:MM")
    report.add_argument("--out", type=Path, help="Write to a new Markdown file")
    export = commands.add_parser("export", help="Write a portable source CSV")
    export.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.action == "import":
            data = args.file.read_bytes()
            if args.file.suffix.lower() == ".json":
                batch, skipped = read_slack_day(data, args.channel or "")
                added, total = import_events(args.case, batch)
                print(f"{skipped} non-original or unsupported items skipped.")
            else:
                added, total = import_batch(args.case, data)
            print(f"{added} records added. {total} records in {args.case}.")
            return
        events = load_case(args.case)
        if args.action == "report":
            at = datetime.strptime(args.at, "%Y-%m-%d %H:%M")
            if not events:
                raise ValueError("Import evidence before requesting a handoff.")
            memory = build_review(events)
            content = handoff(
                memory, args.service, args.env, at, attribute=attribute_for(normalize_component(args.component) or args.component)
            )
        else:
            content = export_csv(events)
        if args.out:
            with args.out.open("x", encoding="utf-8", newline="") as out:
                out.write(content)
        else:
            print(content, end="")
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
