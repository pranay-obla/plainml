"""How much memory training may use, and roughly how much a model will need.

Cross-validation trains one copy of the model per fold, several at once when there are cores to spare.
On large data that can need more memory than the computer has, which freezes or restarts it. These
estimates are rough and lean high: they decide how many folds run at once, and when a random forest
is too big to try.
"""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

FALLBACK = 8e9  # when the computer won't say how much memory it has
SHARE = 0.5  # of the memory, leaving room for everything else that's open
COPIES = 4.5  # of the prepared table, while a model trains on it (boosted models take the most)
RAW_COPIES = 5  # of the columns it was prepared from
CLASS_COPIES = 6  # of a rows × classes table: linear models and boosting keep several
WORKER_BYTES = 4e8  # a process that trains a fold, before it holds any data
NODE_BYTES = 64  # one node of a scikit-learn tree, before its class shares


def total_memory() -> float:
    """The computer's memory in bytes, or the container's limit if that's lower."""
    total = FALLBACK
    try:
        if sys.platform == "win32":
            status = (ctypes.c_ulonglong * 8)()  # MEMORYSTATUSEX: its size and load, then totals
            ctypes.cast(status, ctypes.POINTER(ctypes.c_ulong))[0] = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                total = float(status[1])
        else:
            total = float(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        pass
    for name in ("memory.max", "memory/memory.limit_in_bytes"):  # Docker, cgroups 2 and 1
        try:
            total = min(total, float(Path("/sys/fs/cgroup", name).read_text()))
        except (OSError, ValueError):  # no such file, or "max" for no limit
            continue
    return total


def peak_memory() -> float:
    """The most memory this process has used so far, in bytes (0 on Windows, which can't say)."""
    if sys.platform == "win32":
        return 0.0
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(peak if sys.platform == "darwin" else peak * 1024)  # Linux counts kilobytes


def memory_limit() -> float:
    """How many bytes training may use: half the memory, or PLAINML_MEMORY_GB."""
    try:
        return float(os.environ["PLAINML_MEMORY_GB"]) * 1e9
    except (KeyError, ValueError):
        return SHARE * total_memory()


def fold_bytes(rows: float, columns: int, width: int, n_classes: int) -> float:
    """Memory to train on ``rows`` rows of ``columns`` columns that become ``width`` numbers each."""
    classes = n_classes if n_classes > 2 else 1
    return rows * 8 * (RAW_COPIES * columns + COPIES * width + CLASS_COPIES * classes)


def forest_bytes(trees: int, nodes: float, values: int) -> float:
    """Memory for a forest whose every node stores ``values`` numbers (one per class)."""
    return trees * nodes * (NODE_BYTES + 8 * max(1, values))
