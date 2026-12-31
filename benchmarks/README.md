# Benchmark

How plainml compares with AutoGluon, CatBoost and LightGBM on public OpenML tasks, and how each plainml version
compares with the one before. The results and what they mean are in [docs/benchmark.md](../docs/benchmark.md);
this folder holds the code to rerun it.

## The rules

Fixed before any model was trained, and not changed after:

- **Tasks:** every task in the [AutoML Benchmark](https://openml.github.io/automlbenchmark/)'s two OpenML
  suites ([271](https://www.openml.org/s/271) for classification, [269](https://www.openml.org/s/269)
  for regression) with 500 to 20,000 rows and at most 100 columns, the target included. That's 38 tasks
  (25 classification, 13 regression). None is dropped because of its scores.
- **Splits:** the first 3 of each task's 10 official train/test splits.
- **Metrics:** ROC AUC for two classes, log loss for more, RMSE for regression. Each system is told the
  metric.
- **Time:** 5 minutes for plainml and both AutoGluon presets. A run still going after 20 minutes is
  stopped.
- **Memory:** a run that uses more than 10 GB is stopped. This rule was added during the larger run, after
  plainml filled a 16 GB laptop's memory on `dionis` and the laptop restarted.
- **Failures:** a run that crashes or is stopped scores the same as the do-nothing baseline.
- **Ties:** two scores within 0.1% (relative) of each other.

The larger run uses the same suites and rules with 20,001 to 1,000,000 rows (27 tasks), on the first
official split only. One split is less to go on than three, so read single results there with more caution.

## The systems

| Name | What runs |
|---|---|
| `baseline` | The class shares, or the mean: the score of knowing nothing |
| `lightgbm`, `catboost` | The library's defaults, no tuning, no time limit |
| `plainml` | `plainml.train(..., metric=..., time_budget=300)` with the `boost` extra |
| `autogluon` | AutoGluon's `medium_quality` preset |
| `autogluon_best` | AutoGluon's `best_quality` preset (bagging and stacking) |

plainml refits its winner on every training row. AutoGluon's medium preset keeps some rows back for
validation and doesn't refit, which is why the best preset is in the comparison too.

## Running it

Two Python environments keep the libraries apart:

```bash
python -m venv plain && plain/bin/pip install "plainml[boost]" openml
python -m venv ag && ag/bin/pip install "autogluon.tabular[all]"
```

Then:

```bash
plain/bin/python prepare.py --data data                 # downloads the 38 tasks
ag/bin/python bench.py --data data --python plain/bin/python --autogluon-python ag/bin/python
plain/bin/python summarize.py                           # writes summary.md
```

`bench.py` runs one system on one split at a time and appends each result to `results.jsonl`. Stop it
whenever you like: running it again picks up where it left off. It needs `psutil`, which AutoGluon's
environment already has. Useful options:

- `--systems plainml --results results-new.jsonl` reruns one system into a new file (copy the other
  systems' lines into it first, so the summary compares like with like).
- `--tasks 359955 2073` runs only some tasks, for a quick check.
- For the larger run: `prepare.py --rows 20001 1000000 --folds 1 --tasks-file tasks-large.json
  --drop-cache`, then pass `--folds 1 --tasks-file tasks-large.json` to `bench.py` and
  `--tasks-file tasks-large.json` to `summarize.py`.

To benchmark plainml from a source checkout rather than an install, put the checkout first on
`PYTHONPATH` and set `BENCH_VERSION` to label the results.

The run on the 38 smaller tables is 684 training runs and took about 13 hours on an 8-core laptop. The larger one is
162 runs.

## Files

| File | What it is |
|---|---|
| `prepare.py` | Picks the tasks by the rule above and saves their data and splits |
| `run_one.py` | Trains one system on one split of one task and prints its scores |
| `bench.py` | Runs every system, task and split, one at a time |
| `summarize.py` | Turns a results file into the tables in `summary.md` |
| `tasks.json`, `tasks-large.json` | The tasks, as picked by `prepare.py` |
| `results.jsonl` | plainml 1.1.1 on the 38 tables, beside the other systems |
| `results-1.1.2.jsonl`, `results-1.2.0.jsonl` | The same for those versions. The other systems' lines are copied from `results.jsonl` |
| `results-dev.jsonl` | The same for a development build, labelled 1.3.0.dev1 |
| `results-large.jsonl` | plainml 1.2.0 and every other system on the 27 larger tables |

Results files have one line per run, with its scores, training time and the model that won.
