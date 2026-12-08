"""Score extraction against labeled development and holdout messages."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memorymesh import Evidence, llm  # noqa: E402
from memorymesh.extract import extract  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SPLITS = {
    "dev": DATA_DIR / "extraction_dev.jsonl",
    "heldout_v1": DATA_DIR / "extraction_heldout_v1.jsonl",
    "heldout_v2": DATA_DIR / "extraction_heldout_v2.jsonl",
    "heldout_flags": DATA_DIR / "extraction_heldout_flags.jsonl",
}
REF = datetime(2026, 12, 8, 12, 0)


def key(service, component, value, env, modality):
    return (service, component, value, env, modality)


def run(use_llm: bool, split: str = "heldout_v2") -> dict:
    rows = [json.loads(line) for line in SPLITS[split].read_text(encoding="utf-8").splitlines() if line.strip()]
    tp = fp = fn = exact = 0
    cat = defaultdict(lambda: [0, 0])
    errors = []
    method_used = set()
    for r in rows:
        ev = Evidence(r["id"], r["text"], "bench", r["kind"], REF)
        claims, method = extract(
            ev,
            use_llm=use_llm,
            known_services=tuple(r.get("known_services", ())),
            known_flags=tuple(tuple(p) for p in r.get("known_flags", ())),
        )
        method_used.add(method)
        got = {key(c.entity, c.attribute.removesuffix("_version"), c.value, c.env, c.modality) for c in claims}
        gold = {key(g["service"], g.get("component", "python"), g["value"], g["env"], g["modality"]) for g in r["claims"]}
        tp += len(got & gold)
        fp += len(got - gold)
        fn += len(gold - got)
        ok = got == gold
        exact += ok
        cat[r["category"]][0] += ok
        cat[r["category"]][1] += 1
        if not ok:
            errors.append(
                {
                    "id": r["id"],
                    "category": r["category"],
                    "text": r["text"],
                    "expected": sorted(map(list, gold)),
                    "got": sorted(map(list, got)),
                }
            )
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
    return {
        "messages": len(rows),
        "exact_match": exact,
        "precision": p,
        "recall": rc,
        "f1": f1,
        "by_category": {k: tuple(v) for k, v in sorted(cat.items())},
        "errors": errors,
        "methods": sorted(method_used),
    }


def report(name: str, r: dict) -> None:
    print(f"\n{name}  (methods: {', '.join(r['methods'])})")
    print(
        f"  message exact match {r['exact_match']}/{r['messages']} ({100 * r['exact_match'] / r['messages']:.0f}%)"
        f"   claim precision {r['precision']:.2f}  recall {r['recall']:.2f}  F1 {r['f1']:.2f}"
    )
    print("  by category: " + ", ".join(f"{k} {a}/{b}" for k, (a, b) in r["by_category"].items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="also score the Gemini extractor (needs credentials)")
    ap.add_argument("--show-errors", action="store_true")
    args = ap.parse_args()
    results: dict = {}
    for split in SPLITS:
        results[f"rules/{split}"] = run(use_llm=False, split=split)
        report(f"Rule-based extractor · {split}", results[f"rules/{split}"])
        if args.llm and llm.available():
            results[f"gemini/{split}"] = run(use_llm=True, split=split)
            report(f"Gemini extractor ({llm.MODEL}) · {split}", results[f"gemini/{split}"])
    if args.llm and not llm.available():
        print("\nGemini extractor skipped. Set GEMINI_API_KEY to enable it.")
    if args.show_errors:
        for name, r in results.items():
            for e in r["errors"]:
                print(f"  {name} [{e['id']} {e['category']}] {e['text']!r}\n      expected {e['expected']}\n      got      {e['got']}")
    out = Path(__file__).resolve().parent.parent / "results" / "extraction_bench.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {out.relative_to(out.parent.parent)}")


if __name__ == "__main__":
    main()
