"""Commands for replay, direct questions and saved cases."""

from __future__ import annotations

import argparse
import sys

from . import llm
from .ask import ask
from .demo_data import INCIDENT_TIME, build_memory, t


def _demo(_: argparse.Namespace) -> int:
    mem = build_memory()
    print(f"{'id':5} {'arrived':7} {'decision':18} reason")
    for d in mem.decisions:
        ev = mem.evidence[d.evidence_id]
        print(f"{d.evidence_id:5} {ev.arrival:%H:%M}   {d.action:18} {d.reason}")
    q = ("checkout", "python_version", "prod")
    actual = mem.value_at(*q, at=INCIDENT_TIME)
    known = mem.value_at(*q, at=INCIDENT_TIME, known_at=INCIDENT_TIME)
    print(f"\nRetrospective (all evidence):   Python {actual.value}  [{actual.status}, {actual.confidence}]")
    print(f"  {actual.explanation}")
    print(f"Knowable at {INCIDENT_TIME:%H:%M}:            Python {known.value}  [{known.status}, {known.confidence}]")
    print(f"  {known.explanation}")
    return 0


def _ask(args: argparse.Namespace) -> int:
    r = ask(build_memory(), args.question, t(args.now))
    print(f"[{r.planner} -> {r.plan.tool}]\n{r.text}")
    return 0


def _case(args: argparse.Namespace) -> int:
    from . import case

    sys.argv = ["kivaro case", *args.rest]
    case.main()
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    offline = "--offline" in argv[:1]
    rest = argv[1:] if offline else argv
    if rest[:1] == ["case"]:  # the case tool owns its own argument parser
        if offline:
            llm.disable("disabled by --offline")
        return _case(argparse.Namespace(rest=rest[1:]))

    parser = argparse.ArgumentParser(prog="kivaro", description="Conflict-aware memory for incident response.")
    parser.add_argument("--offline", action="store_true", help="never call the language model")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="replay the checkout incident").set_defaults(fn=_demo)
    p_ask = sub.add_parser("ask", help="ask a question about the checkout incident")
    p_ask.add_argument("question")
    p_ask.add_argument("--now", default="10:40", help="replay clock, HH:MM (default 10:40)")
    p_ask.set_defaults(fn=_ask)
    p_case = sub.add_parser("case", help="manage a local SQLite incident case", add_help=False)
    p_case.add_argument("rest", nargs=argparse.REMAINDER)
    p_case.set_defaults(fn=_case)
    args = parser.parse_args(argv)
    if args.offline:
        llm.disable("disabled by --offline")
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
