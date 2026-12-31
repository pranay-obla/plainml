"""Run every system on every task and fold, one at a time, and append to results.jsonl.

Stop it whenever you like: running it again picks up where it left off. A run that crashes, passes the
hard stop or uses too much memory is kept as an error, and summarize.py scores it as the do-nothing
baseline. The memory limit is there because a run that fills the memory can take the computer down.
"""

import argparse
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil

HERE = Path(__file__).parent
SYSTEMS = ["baseline", "lightgbm", "catboost", "plainml", "autogluon", "autogluon_best"]


def footprint(pid: int) -> int:
    """A process's memory in bytes. On macOS that includes what was compressed, which rss leaves out."""
    if sys.platform != "darwin":
        return psutil.Process(pid).memory_info().rss
    usage = (ctypes.c_uint64 * 64)()  # rusage_info_v0: a 16-byte id, then 8-byte counters
    ctypes.CDLL(None).proc_pid_rusage(pid, 0, ctypes.byref(usage))
    return usage[9]  # ri_phys_footprint


def memory_used(pid: int) -> float:
    """Gigabytes used by a process and everything it started."""
    total = 0
    try:
        for process in [psutil.Process(pid), *psutil.Process(pid).children(recursive=True)]:
            total += footprint(process.pid)
    except psutil.NoSuchProcess:
        pass
    return total / 1e9


def wait(process: subprocess.Popen, hard_stop: int, memory_limit: float) -> tuple[str, str, str]:
    """Wait for a run, stopping it at either limit. Returns its output, its errors and why it was stopped."""
    start, stopped = time.time(), ""
    while True:
        try:
            return *process.communicate(timeout=0.5), stopped
        except subprocess.TimeoutExpired:
            if time.time() - start > hard_stop:
                stopped = f"killed after {hard_stop}s"
            elif memory_used(process.pid) > memory_limit:
                stopped = f"killed for using more than {memory_limit:g} GB of memory"
        if stopped:
            try:
                for child in psutil.Process(process.pid).children(recursive=True):
                    child.kill()
            except psutil.NoSuchProcess:
                pass
            process.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--python", required=True, help="python with plainml[boost]")
    parser.add_argument("--autogluon-python", required=True, help="python with autogluon.tabular")
    parser.add_argument("--limit", type=int, default=300, help="seconds for plainml and AutoGluon")
    parser.add_argument(
        "--hard-stop", type=int, default=1200, help="seconds before a run is killed"
    )
    parser.add_argument(
        "--memory-limit", type=float, default=10, help="gigabytes before a run is killed"
    )
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--tasks", type=int, nargs="*", help="only these tasks (a trial run)")
    parser.add_argument("--results", type=Path, default=HERE / "results.jsonl")
    parser.add_argument(
        "--systems", nargs="*", choices=SYSTEMS, help="only these systems (a rerun)"
    )
    parser.add_argument(
        "--tasks-file", default="tasks.json", help="the task list, beside this file"
    )
    args = parser.parse_args()

    tasks = json.loads((HERE / args.tasks_file).read_text())
    tasks = [t for t in tasks if not args.tasks or t["task"] in args.tasks]
    rows = args.results.read_text().splitlines() if args.results.exists() else []
    done = {(r["system"], r["task"], r["fold"]) for r in map(json.loads, rows)}
    # fold by fold, so every task has a result early on
    systems = [s for s in SYSTEMS if not args.systems or s in args.systems]
    jobs = [(s, t, f) for f in range(args.folds) for t in tasks for s in systems]
    jobs = [j for j in jobs if (j[0], j[1]["task"], j[2]) not in done]
    for i, (system, task, fold) in enumerate(jobs, 1):
        python = args.autogluon_python if system.startswith("autogluon") else args.python
        command = [python, str(HERE / "run_one.py"), system, str(task["task"]), str(fold)]
        command += [
            "--data",
            str(args.data),
            "--limit",
            str(args.limit),
            "--tasks-file",
            args.tasks_file,
        ]
        start = time.time()
        # each run gets its own temp folder, deleted afterwards: saved models add up
        scratch = tempfile.TemporaryDirectory(prefix="plainml-bench-", ignore_cleanup_errors=True)
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
            env={**os.environ, "TMPDIR": scratch.name},
        )
        out, err, stopped = wait(process, args.hard_stop, args.memory_limit)
        lines = [x for x in out.splitlines() if x.startswith("RESULT ")]
        error = stopped or (err.strip().splitlines() or ["no output"])[-1][:300]
        scratch.cleanup()
        if lines and not stopped:
            record = json.loads(lines[-1][7:])
        else:
            record = {
                "system": system,
                "task": task["task"],
                "name": task["name"],
                "fold": fold,
                "error": error,
            }
        record["wall_seconds"] = round(time.time() - start, 1)
        with args.results.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(
            f"[{i}/{len(jobs)}] {system} {task['name']} fold {fold}:",
            record.get("score", record.get("error")),
            f"({record['wall_seconds']}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
