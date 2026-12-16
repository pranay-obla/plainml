"""Turn results.jsonl into summary.md. Every choice here was made before the full run.

Scores are first averaged over a task's folds. A failed run scores the same as the do-nothing baseline.
"Share of AutoGluon's gain" is how much of the improvement that AutoGluon's best_quality preset makes
over that baseline a system also gets: 0% is no better than the baseline, 100% matches AutoGluon.
"""

import argparse
import json
from pathlib import Path
from statistics import median

import pandas as pd

HERE = Path(__file__).parent
NAMES = {
    "plainml": "plainml",
    "autogluon_best": "AutoGluon (best)",
    "autogluon": "AutoGluon (medium)",
    "catboost": "CatBoost (defaults)",
    "lightgbm": "LightGBM (defaults)",
    "baseline": "Do-nothing baseline",
}
TIE = 0.001  # relative loss difference below which two systems tie


def losses(records: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Loss per task and system (lower is better), fit seconds, and failures per system."""
    frame = pd.DataFrame(records)
    # only folds every system has tried, so an unfinished run never compares unequal sets
    tried = frame.groupby(["task", "fold"])["system"].nunique()
    complete = tried[tried == len(NAMES)].index
    frame = frame.set_index(["task", "fold"]).loc[complete].reset_index()
    if "error" not in frame:
        frame["error"] = None
    failed = frame["score"].isna()
    metric = frame.groupby("task")["metric"].transform("first")
    frame["loss"] = frame["score"].where(metric != "roc_auc", 1 - frame["score"])
    base = frame[frame.system == "baseline"].set_index(["task", "fold"])["loss"]
    keys = pd.MultiIndex.from_frame(frame[["task", "fold"]])
    frame.loc[failed, "loss"] = base.reindex(keys).to_numpy()[failed]
    loss = frame.pivot_table(index="task", columns="system", values="loss")
    seconds = frame.pivot_table(index="task", columns="system", values="fit_seconds")
    return loss, seconds, failed.groupby(frame.system).sum()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results.jsonl")
    parser.add_argument("--out", type=Path, default=HERE / "summary.md")
    parser.add_argument("--tasks-file", default="tasks.json")
    args = parser.parse_args()
    records = [json.loads(x) for x in args.results.read_text().splitlines()]
    loss, seconds, failures = losses(records)
    info = {t["task"]: t for t in json.loads((HERE / args.tasks_file).read_text())}

    gain = loss.rsub(loss["baseline"], axis=0)
    share = gain.div(gain["autogluon_best"], axis=0)[gain["autogluon_best"] > 0]
    ranks = loss.drop(columns="baseline").rank(axis=1)
    lines = [
        f"{len(loss)} tasks. Lower rank is better.",
        "",
        "| System | Median share of AutoGluon best's gain | Mean rank of 5 | Beats the baseline | Median training time | Failed runs |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, name in NAMES.items():
        rank = f"{ranks[key].mean():.2f}" if key in ranks else ""
        lines.append(
            f"| {name} | {share[key].median():.1%} | {rank} | {(gain[key] > 0).sum()} of {len(loss)} "
            f"| {median(seconds[key].dropna()):.1f} s | {failures[key]} |"
        )
    lines += [
        "",
        "plainml against each, task by task:",
        "",
        "| Against | Wins | Ties | Losses |",
        "|---|---:|---:|---:|",
    ]
    for key in ("autogluon_best", "autogluon", "catboost", "lightgbm"):
        change = (loss["plainml"] - loss[key]) / loss[key]
        wins, defeats = (change < -TIE).sum(), (change > TIE).sum()
        lines.append(f"| {NAMES[key]} | {wins} | {len(loss) - wins - defeats} | {defeats} |")

    metric = {r["task"]: r["metric"] for r in records if "metric" in r}
    shown = {"roc_auc": "AUC ↑", "log_loss": "log loss ↓", "rmse": "RMSE ↓"}
    order = list(NAMES)
    lines += ["", "| Task | Rows | Metric | " + " | ".join(NAMES[k] for k in order) + " |"]
    lines.append("|---|---:|---|" + "---:|" * len(order))
    for task in sorted(loss.index, key=lambda t: (info[t]["kind"], info[t]["rows"])):
        values = loss.loc[task, order]
        best = values.min()
        cells = []
        for v in values:
            text = f"{1 - v if metric[task] == 'roc_auc' else v:,.4g}"
            cells.append(f"**{text}**" if v == best else text)
        link = f"[{info[task]['name']}](https://www.openml.org/t/{task})"
        lines.append(
            f"| {link} | {info[task]['rows']:,} | {shown[metric[task]]} | "
            + " | ".join(cells)
            + " |"
        )
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
