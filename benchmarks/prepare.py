"""Pick the benchmark tasks by a fixed rule and save their data and official folds locally.

Tasks: every one in the AutoML Benchmark's two OpenML suites (271 classification, 269 regression)
with 500 to 20,000 rows and at most 100 columns, the target included. The rule was fixed before any
model was trained, and no task is removed because of its scores.

The larger run (tasks-large.json) uses the same suites and rule with 20,001 to 1,000,000 rows, and only
the first official fold. It too was fixed before any of its scores existed.
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import openml

SUITES = {"classification": 271, "regression": 269}
MAX_COLUMNS = 100


def load(dataset_id: int, target: str):
    """Load a dataset from OpenML's Parquet copy, or from the original ARFF file if that copy is broken.

    Some are broken on the server: in December 2026, dataset 41147 (albert) was cut off at 17 MiB.
    """
    try:
        dataset = openml.datasets.get_dataset(dataset_id, download_data=False)
        X, y, _, _ = dataset.get_data(target=target)
    except Exception as error:
        print(f"dataset {dataset_id}: using the ARFF file, Parquet failed ({error})", flush=True)
        folder = Path(openml.config.get_cache_directory()) / "datasets" / str(dataset_id)
        shutil.rmtree(folder, ignore_errors=True)
        os.environ["OPENML_SKIP_PARQUET"] = "true"
        try:
            dataset = openml.datasets.get_dataset(dataset_id, download_data=False)
            X, y, _, _ = dataset.get_data(target=target)
        finally:
            del os.environ["OPENML_SKIP_PARQUET"]
    return X, y


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="where to keep the datasets")
    parser.add_argument("--folds", type=int, default=3, help="how many of the 10 official folds")
    parser.add_argument(
        "--rows", type=int, nargs=2, default=(500, 20_000), help="smallest, largest"
    )
    parser.add_argument("--tasks-file", default="tasks.json", help="where to list the tasks")
    parser.add_argument("--drop-cache", action="store_true", help="delete OpenML's copy once saved")
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)

    tasks = []
    for kind, suite in SUITES.items():
        for task_id in openml.study.get_suite(suite).tasks:
            task = openml.tasks.get_task(task_id, download_splits=False)
            dataset = openml.datasets.get_dataset(
                task.dataset_id, download_data=False, download_qualities=True
            )
            rows = int(dataset.qualities["NumberOfInstances"])
            columns = int(dataset.qualities["NumberOfFeatures"])
            if not (args.rows[0] <= rows <= args.rows[1] and columns <= MAX_COLUMNS):
                continue
            X, y = load(task.dataset_id, task.target_name)
            frame = X.copy()
            frame["__target__"] = y.astype(str) if kind == "classification" else y.astype(float)
            for column in frame.columns[:-1]:  # parquet has no sparse columns
                if hasattr(frame[column], "sparse"):
                    frame[column] = frame[column].sparse.to_dense()
            frame.to_parquet(args.data / f"{task_id}.parquet")
            splits = {}
            for fold in range(args.folds):
                train, test = task.get_train_test_split_indices(fold=fold)
                splits[f"train{fold}"], splits[f"test{fold}"] = train, test
            np.savez_compressed(args.data / f"{task_id}.npz", **splits)
            if args.drop_cache:  # big datasets: keep only our parquet copy
                cache = Path(openml.config.get_cache_directory())
                shutil.rmtree(cache / "datasets" / str(task.dataset_id), ignore_errors=True)
            tasks.append(
                {
                    "task": int(task_id),
                    "name": dataset.name,
                    "kind": kind,
                    "rows": rows,
                    "columns": columns,
                    "classes": int(y.nunique()) if kind == "classification" else 0,
                }
            )
            print(tasks[-1], flush=True)
    tasks.sort(key=lambda t: (t["rows"], t["task"]))
    Path(__file__).with_name(args.tasks_file).write_text(json.dumps(tasks, indent=1) + "\n")
    print(f"{len(tasks)} tasks")


if __name__ == "__main__":
    main()
