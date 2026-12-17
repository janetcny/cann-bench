#!/usr/bin/env python3
"""Record stage boundaries around the standard staged evaluator."""

import argparse
from functools import wraps
import json
from pathlib import Path
from time import time_ns

from kernel_eval import staged_eval


def measure(args, path):
    compile_stage = staged_eval._compile
    make_config = staged_eval._make_config
    save_report = staged_eval._save_report
    with path.open("x", buffering=1) as trace:
        def mark(event, **values):
            trace.write(json.dumps({"event": event, "time_ns": time_ns(), **values}) + "\n")

        @wraps(compile_stage)
        def timed_compile(*args, **kwargs):
            mark("compile_start")
            code = compile_stage(*args, **kwargs)
            if code == 0:
                mark("precision_start")
            return code

        @wraps(make_config)
        def timed_config(*args, enable_profiler, **kwargs):
            nonlocal profiling_started
            if enable_profiler and not profiling_started:
                mark("performance_start")
                profiling_started = True
            return make_config(*args, enable_profiler=enable_profiler, **kwargs)

        @wraps(save_report)
        def timed_report(*args, stage, **kwargs):
            if stage == "performance":
                mark("reports_start")
            result = save_report(*args, stage=stage, **kwargs)
            if stage == "final":
                mark("final_report_complete")
            return result

        profiling_started = False
        staged_eval._compile = timed_compile
        staged_eval._make_config = timed_config
        staged_eval._save_report = timed_report
        mark("evaluator_start")
        try:
            code = staged_eval.run(args)
            mark("evaluator_exit", exit_code=code)
            return code
        finally:
            staged_eval._compile = compile_stage
            staged_eval._make_config = make_config
            staged_eval._save_report = save_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--stage-trace", required=True, type=Path)
    trace, remaining = parser.parse_known_args()
    raise SystemExit(measure(staged_eval.create_parser().parse_args(remaining), trace.stage_trace))
