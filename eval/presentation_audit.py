"""Capture scoped presentation metrics without estimating missing model usage."""

from __future__ import annotations

import argparse
import ctypes
import json
import platform
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

from memorymesh import llm
from memorymesh.agent import investigate
from memorymesh.review import handoff, read_evidence
from memorymesh.scenario import load

ROOT = Path(__file__).resolve().parents[1]


def process_memory() -> dict:
    if platform.system() != "Windows":
        return {"scope": "Python measurement process", "status": "not measured on this platform"}

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong)] + [
            (name, ctypes.c_size_t)
            for name in ("peak_working_set", "working_set", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return {"scope": "Python measurement process", "status": "measurement unavailable"}
    return {
        "scope": "Python measurement process, excludes Streamlit server/browser and Google's model infrastructure",
        "working_set_mib": round(counters.working_set / 1024**2, 2),
        "peak_working_set_mib": round(counters.peak_working_set / 1024**2, 2),
    }


def input_case(name: str):
    if name == "refunds-flag":
        memory = read_evidence((ROOT / "examples" / "refunds-incident.csv").read_bytes())
        at = datetime(2026, 12, 8, 14, 5)
        return memory, "refunds", "flag:fast_refunds", at
    scenario = load(name)
    return scenario.memory(), scenario.service, scenario.attribute, scenario.incident


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cloud", action="store_true")
    args = parser.parse_args()
    rows = []
    for name in ("checkout-python", "payments-postgres", "refunds-flag"):
        for _ in range(5):
            memory, service, fact, at = input_case(name)
            question = f"At {at:%Y-%m-%d %H:%M}, what was in effect for {service} prod {fact}, and what could on-call have known?"
            investigate(memory, question, use_cloud=False)
            handoff(memory, service, "prod", at, attribute=fact)
        durations = []
        for _ in range(100):
            start = time.perf_counter()
            memory, service, fact, at = input_case(name)
            local = investigate(memory, question, use_cloud=False)
            handoff(memory, service, "prod", at, attribute=fact)
            durations.append((time.perf_counter() - start) * 1000)
        row = {
            "scenario": name,
            "records": len(memory.evidence),
            "question": question,
            "local_pipeline": {
                "median_ms": round(statistics.median(durations), 2),
                "p95_ms": round(sorted(durations)[94], 2),
                "model_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "citations": local.cited,
            },
        }
        if args.cloud and llm.available():
            responses = []
            request_attempts = 0
            deadline = time.monotonic() + 15

            def generate(body, *, deadline=deadline, responses=responses):
                nonlocal request_attempts
                request_attempts += 1
                payload = llm.generate(body, deadline=deadline)
                responses.append({"model_version": payload.get("modelVersion"), "usage": payload.get("usageMetadata", {})})
                return payload

            result = investigate(memory, question, client=generate)
            row["cloud"] = {
                "status": "completed" if not result.error else "failed",
                "model": llm.MODEL,
                "usage": result.usage,
                "request_attempts": request_attempts,
                "responses_with_metadata": responses,
                "tools": [step.tool for step in result.steps],
                "citations": result.cited,
                "unknown_citations": result.unknown_citations,
                "answer": result.answer,
                "stop": result.stop,
                "error": result.error,
                "measurement_scope": "One cloud investigation per scenario, 15-second deadline, excludes evidence loading and browser rendering",
            }
            if not responses:
                row["cloud"]["usage"]["input_tokens"] = None
                row["cloud"]["usage"]["output_tokens"] = None
        else:
            row["cloud"] = {"status": "not measured", "reason": "No configured key or --cloud not selected"}
        rows.append(row)
        print(json.dumps({"scenario": name, "local": row["local_pipeline"], "cloud": row["cloud"]}, ensure_ascii=False), flush=True)
    output = {
        "captured_utc": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "local_method": "5 warmups, 100 runs. File reading + extraction + memory build + local investigation + Markdown report. Excludes UI and network.",
        "browser_end_to_end_latency": "not measured",
        "gpu_used_locally": "none",
        "local_gpu_vram_gb": 0,
        "cloud_gpu_vram": "provider managed, unknown",
        "ram": process_memory(),
        "scenarios": rows,
    }
    path = ROOT / "results" / "presentation_audit.json"
    path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"saved": str(path), "ram": output["ram"]}), flush=True)


if __name__ == "__main__":
    main()
