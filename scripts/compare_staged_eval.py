#!/usr/bin/env python3
"""Compare two completed staged jobs with matching fixtures and reference bytes."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


PHASES = ("precision", "performance")
ROLES = ("golden", "same_precision")


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def read_config(path):
    return dict(line.split("=", 1) for line in path.read_text().splitlines() if line)


def stage_seconds(run):
    trace = {}
    for row in read_rows(run / "stage-trace.jsonl"):
        # Older traces also mark the per-case profiler's configuration.
        # The first marker is the start of the entire performance stage.
        if row["event"] == "performance_start" and row["event"] in trace:
            continue
        if row["event"] in trace:
            raise ValueError(f"{run}: duplicate stage marker {row['event']}")
        trace[row["event"]] = row
    if int((run / "exit-code").read_text()) != 0 or trace["evaluator_exit"]["exit_code"] != 0:
        raise ValueError(f"{run}: unsuccessful staged job")
    boundary_names = ("compile_start", "precision_start", "performance_start", "reports_start", "final_report_complete")
    boundaries = [int((run / "container-start.ns").read_text())]
    boundaries.extend(trace[name]["time_ns"] for name in boundary_names)
    if boundaries != sorted(boundaries):
        raise ValueError(f"{run}: stage times are out of order")
    stages = ("startup", "compile", "precision", "performance", "report_generation")
    times = {
        name: (last - first) / 1e9
        for name, first, last in zip(stages, boundaries[:-1], boundaries[1:], strict=True)
    }
    times["total"] = (boundaries[-1] - boundaries[0]) / 1e9
    times["archive"] = (int((run / "archive-finish.ns").read_text())
                        - int((run / "archive-start.ns").read_text())) / 1e9
    return times


def final_report(run, expected_cases):
    finals = []
    for path in (run / "reports").glob("*.json"):
        report = json.loads(path.read_text())
        if isinstance(report, dict) and report.get("result_stage") == "final":
            finals.append(report)
    if len(finals) != 1:
        raise ValueError(f"{run}: expected a unique final report")
    report = finals[0]
    if (report["total_cases"] != expected_cases or report["passed_cases"] != expected_cases
            or report["failed_cases"] or not report["contains_performance"]):
        raise ValueError(f"{run}: incomplete precision or performance results")
    cases = [case for op in report["operators"] for case in op["cases"]]
    measured = {str(case["case_id"]): case["elapsed_us"] for case in cases
                if case["status"] == "success" and (case.get("elapsed_us") or 0) > 0}
    if len(measured) != expected_cases:
        raise ValueError(f"{run}: valid NPU measurements for {len(measured)} of {expected_cases} cases")
    return measured


def reference_audit(run, count):
    seen = {}
    for row in read_rows(run / "reference-audit.jsonl"):
        key = (row["phase"], row["case"], row["role"])
        previous = seen.setdefault(key, row)
        if previous != row:
            raise ValueError(f"{run}: repeated reference changed for {key}")
    cases = {case for phase, case, role in seen}
    expected = {(phase, case, role) for phase in PHASES for case in cases for role in ROLES}
    if len(cases) != count or seen.keys() != expected:
        raise ValueError(f"{run}: missing or unexpected reference rows")
    return seen


def compare(baseline, candidate, count, expected_arm):
    left = read_config(baseline / "config.txt")
    right = read_config(candidate / "config.txt")
    varying = {"mode", "startup_math_threads"}
    if ({key: value for key, value in left.items() if key not in varying}
            != {key: value for key, value in right.items() if key not in varying}
            or left["startup_math_threads"] != "1" or right["startup_math_threads"] != "4"
            or (baseline / "input-sha256.txt").read_text() != (candidate / "input-sha256.txt").read_text()):
        raise ValueError("The jobs do not share a device, fixture, build, and benchmark configuration")
    baseline_perf = final_report(baseline, count)
    candidate_perf = final_report(candidate, count)
    if baseline_perf.keys() != candidate_perf.keys():
        raise ValueError("The final reports contain different cases")
    a, b = reference_audit(baseline, count), reference_audit(candidate, count)
    if a.keys() != b.keys() or any(a[key]["output"] != b[key]["output"] for key in a):
        raise ValueError("Baseline and routed reference outputs differ")
    if any(row["threads"] != 1 or row["route"] != "stock" for row in a.values()):
        raise ValueError("The baseline did not use stock single-thread references")
    dispatched = defaultdict(set)
    for (phase, case, role), row in b.items():
        if row.get("arm_calls", 0):
            if role != "same_precision":
                raise ValueError(f"Unexpected ARM dispatch for {case} {role}")
            dispatched[phase].add(int(case.rsplit("_", 1)[1]))
    if any(dispatched[phase] != expected_arm for phase in PHASES):
        raise ValueError("The optimized job did not exercise the expected ARM routes in both stages")
    before, after = stage_seconds(baseline), stage_seconds(candidate)
    return {
        "physical_npu": int(left["physical_npu"]),
        "cpu_set": left["cpu_set"],
        "cpu_quota": int(left["cpu_quota"]),
        "cases_per_run": count,
        "valid_npu_measurements_per_run": count,
        "byte_exact_reference_pairs": len(a),
        "arm_case_ids_by_phase": {phase: sorted(dispatched[phase]) for phase in PHASES},
        "stage_timings_s": {
            name: {
                "baseline": before[name], "optimized": after[name],
                "saved": before[name] - after[name],
                "saved_pct": (before[name] - after[name]) * 100 / before[name],
            }
            for name in before
        },
        "npu_case_elapsed_us": {"baseline": baseline_perf, "optimized": candidate_perf},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--cases", type=int, required=True)
    parser.add_argument("--arm-cases", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summary = compare(args.baseline, args.candidate, args.cases, set(args.arm_cases))
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
