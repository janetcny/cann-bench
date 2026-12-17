#!/usr/bin/env python3
"""Qualify overlapping LSTM reference workers against stock one-thread outputs."""

import argparse
import json
import logging
from pathlib import Path

from kernel_eval.config import Config
from kernel_eval.data.tensor_cache import case_seed
from kernel_eval.eval.evaluator import Evaluator
from verify_cpu_reference_routes import results, signature


TASK = "level4/lstm"
ROLES = ("golden", "same_precision")
THREADS = {"stock_one": 1, "stock_two": 2, "stock_three": 3}


class PairLog(logging.Handler):
    def __init__(self):
        super().__init__()
        self.execution = None

    def emit(self, record):
        if record.msg.startswith("Paired LSTM %s threads="):
            self.execution = record.args


def verify(args):
    baseline = results(args.baseline)
    plan = json.loads(args.plan.read_text())
    manifest = json.loads(args.manifest.read_text())
    pairs = {}
    for case_id, role in baseline:
        if role == "golden":
            pairs[baseline[case_id, role]["key"]] = {
                "same_precision": baseline[case_id, "same_precision"]["key"],
                "threads": [THREADS[plan[case_id][r]] for r in ROLES],
            }
    expected = {case_id for case_id, _ in baseline}
    if not expected or len(baseline) != 2 * len(expected):
        raise ValueError("Expected both stock references for every LSTM case")

    cfg = Config(tasks_root=str(args.tasks_root), device_type="cpu", enable_profiler=False,
                 cpu_reference_routes=str(args.manifest), cpu_reference_arm_library="")
    evaluator = Evaluator(cfg)
    logger = logging.getLogger("kernel_eval.eval.cpu_reference")
    audit = PairLog()
    logger.addHandler(audit)
    logger.setLevel(logging.INFO)
    verified = []
    try:
        router = evaluator._cpu_reference_router
        if not router.runtime_matches or router.thread_budget != 4:
            raise RuntimeError("Paired qualification requires the recorded runtime and four CPU slots")
        if router.lstm_pairs and router.lstm_pairs != pairs:
            raise RuntimeError("The saved paired manifest does not match the baseline fixtures")
        if not router.lstm_pairs:
            router.lstm_pairs = pairs
        for case in evaluator.case_loader._load_operator_cases(args.tasks_root / TASK):
            case_id = case.get_case_id_str()
            if case_id not in expected:
                continue
            seed = case_seed(case, cfg.eval_seed)
            inputs = evaluator.data_generator.generate_input_tensors_from_case(
                case.input_shapes, case.dtypes, case.value_ranges, seed=seed,
            )
            fn = evaluator.golden_loader.get_golden_function(TASK)
            oracle = evaluator._oracle_reference_func(TASK, fn)
            gold_inputs = evaluator._apply_golden_precision(inputs)
            gold_params = evaluator.param_builder.build_call_params(oracle, case, gold_inputs)
            native = evaluator._bench_reference_func(TASK, fn)
            native_params = evaluator.param_builder.build_call_params(native, case, inputs)
            for role, params in zip(ROLES, (gold_params, native_params), strict=True):
                if signature(params) != baseline[case_id, role]["input"]:
                    raise RuntimeError(f"{case_id} {role}: inputs differ from the one-thread baseline")
            audit.execution = None
            actual = evaluator._run_paired_lstm(case, fn, oracle, gold_params, gold_inputs, inputs)
            if actual is None or audit.execution is None:
                raise RuntimeError(f"{case_id}: did not use the paired implementation")
            gold, native_output = actual
            for role, output in zip(ROLES, (gold.outputs, native_output), strict=True):
                if signature(output) != baseline[case_id, role]["output"]:
                    raise RuntimeError(f"{case_id} {role}: output bytes differ")
            observed_case, threads, pids, overlap = audit.execution
            if observed_case != case_id or len(set(pids)) != 2 or overlap <= 0:
                raise RuntimeError(f"{case_id}: reference execution did not overlap")
            verified.append({"case": case_id, "threads": threads, "overlap_ns": overlap})
            print(f"{case_id}: both references byte exact, overlap {overlap / 1e9:.3f}s", flush=True)
            del actual, gold, native_output, inputs, gold_inputs, gold_params, native_params
        if {row["case"] for row in verified} != expected:
            raise RuntimeError("Missing cases from the paired qualification")
    finally:
        logger.removeHandler(audit)
        evaluator.shutdown()

    manifest["lstm_pairs"] = pairs
    args.verified_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    args.output.write_text(json.dumps(verified, indent=2) + "\n")
    print(f"Byte exact with actual overlap: {len(verified)} cases / {2 * len(verified)} references")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("tasks-root", "baseline", "plan", "manifest", "verified-manifest", "output"):
        parser.add_argument("--" + option, required=True, type=Path)
    verify(parser.parse_args())
