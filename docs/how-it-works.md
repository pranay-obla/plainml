# How plainml works

This page follows a dataset through plainml, step by step, with the limits and rules it uses along the way.
Read it when you want to know why a column was ignored, why a model was skipped, or how far to trust a
score.

## 1. Reading the data

plainml reads these sources, on the command line and in Python:

| Source | Formats |
|---|---|
| Delimited text | `.csv`, `.tsv`, `.tab`, `.txt` |
| Excel | `.xlsx`, `.xlsm`, `.xls` |
| Columnar files | `.parquet`, `.pq`, `.feather` |
| JSON | `.json`, and one object per line: `.jsonl`, `.ndjson` |
| Compressed files | any of the text formats with `.gz`, `.zip`, `.bz2` or `.xz` on the end |
| Links | `http://`, `https://`, `s3://`, `gs://` |
| Databases | SQLite, PostgreSQL, MySQL, MariaDB, SQL Server, Oracle and DuckDB addresses, with `--table NAME` or `--query SQL` |

Parquet and databases need the `formats` extra, apart from SQLite, which works without it. A password in a
database address is never printed.

Files exported from other programs have their quirks, and these are handled for you:

- The delimiter is worked out from the file, so a "CSV" separated by semicolons, tabs or `|` reads
  correctly.
- UTF-8 is tried first, with or without the byte-order mark Excel adds, then older Windows encodings.
- A workbook with several sheets uses the largest one and names it in a warning. Choose another with
  `--sheet`.
- CSV and Parquet files over 200 MB are read with polars when it's installed (the `fast` extra), which is
  quicker. `--engine pandas` or `--engine polars` forces one.
- A file with no rows, or with two columns of the same name, is refused with an explanation.
- A mistyped file or column name gets a "did you mean" suggestion.

plainml also takes a fingerprint of the data (the first 16 characters of a SHA-256 hash). It's saved with
the run, so `plainml compare` can tell you when two runs used different data.

## 2. Working out what each column is

Every column becomes one of these:

| Kind | How it's recognised | What happens to it |
|---|---|---|
| number | numeric values, or text where at least 95% of the values read as numbers, such as `$1,200`, `45%` or `(12)` for minus 12 | blanks are filled with the median and flagged, then the column is scaled |
| category | text or codes that repeat | one column per value (one-hot encoding), for the 24 most common values plus an "other" column |
| date | at least 90% of the values parse as dates; day-first and month-first are both tested | split into year, month, day, weekday, hour and "is weekend" |
| free text | four or more words on average, and at least half the values different | word features (TF-IDF), up to 300 words per column, with common English words left out |
| ID | a name like an ID with nearly every value different, a row counter such as 1, 2, 3…, or text that is different in nearly every row | left out; `--keep COLUMN` uses it anyway |
| constant or empty | one value, or none | left out |

Some details matter more often than you'd expect:

- Numbers with leading zeros, such as zip codes, stay categories, so `02134` doesn't become 2134.
- `1`, `1.0` and `"1"` count as the same category. A mixture of the three is common in spreadsheets.
- A blank category becomes its own value, "(missing)", because a blank often means something.
- Blanks in number columns keep a "was blank" flag for the same reason.
- A category the model has never seen is accepted when predicting. It's treated as uncommon.
- Dates that mix time zones are converted to UTC.

The 25-column limit on categories has a cost. When a column has hundreds of values that all matter, such as
employee or product numbers, plainml keeps only the most common ones, and tools with a richer encoding
usually do better. The `Amazon_employee_access` table in the [benchmark](benchmark.md) shows this.

`plainml profile DATA` shows how every column was understood, without training anything.

## 3. Checking the data

Before training you get warnings about anything that could make the results misleading:

| Warning | When it appears |
|---|---|
| Possible leak | a number column with a correlation of 0.98 or more with the target, a column identical to it, or a category where each value maps to one class |
| Imbalanced classes | the rarest class is under 20% of rows and at least three times rarer than the commonest, or ten times rarer |
| Very small data | fewer than 50 rows |
| Mostly blank column | 40% or more of its cells are blank |
| Many values | a category column with more than 50 different values |
| Many classes | more than 20 |
| Skewed target | a regression target with a long tail; `--log-target` may help |
| Duplicate rows | identical rows, which can end up on both sides of a split |
| Rows that belong together | a column that looks like a repeating ID, or dates; see `--group` and `--time` below |

A leak is the one to take seriously. A column that is calculated from the target, or only filled in after the
outcome is known, gives scores you'll never see in real use. Remove it with `--drop COLUMN`.

## 4. Choosing the task

- True/false, text, or whole numbers with at most 10 different values mean classification.
- Other numbers mean regression.
- Several targets at once are allowed when they're all yes/no (multi-label classification) or all numbers
  (multi-output regression).

`--task classification` or `--task regression` overrides the choice. Rows where the target is blank are
dropped, and so is a class with a single row, since it can't be in both the training rows and the test. If the
target is a date, plainml points you to `plainml forecast`. Training needs at least 10 usable rows, though
results from a table that small mean very little.

## 5. Splitting the data

plainml sets aside 20% of rows (`--test-size`) before any model is trained. For classification the split keeps
each class's share. No model sees those rows until the winner has been chosen.

The remaining rows go through cross-validation: each model is trained and scored 5 times (`--cv`), each time
on a different slice. The leaderboard shows the average and the spread (±). Filling blanks, scaling and every
other preparation step is learned inside each fold, so nothing about the scoring rows leaks into training.
When a class has fewer rows than there are folds, plainml uses fewer folds.

A random split assumes that every row stands alone. Two common kinds of data break that assumption, and a
random split then makes scores look better than they'll be.

**Several rows per customer, patient or store.** With a random split, the test holds customers the model has
already met, and it can score well by recognising them. `--group customer_id` keeps each customer's rows on
one side, in the test and in every fold, so the score is for customers it hasn't met. It needs at least four
groups. The group column isn't used as an input unless you add `--keep`.

**Rows that build up over time.** With a random split, the test holds days that fall between the ones trained
on. `--time date` tests on the latest rows, and each fold trains on earlier rows and scores later ones. Rows
that share the cutoff time all go into the test. Rows with no date are left out. For classification, scoring
starts once every class has appeared.

Use one or the other. Threshold tuning and `--calibrate` still pick their settings on shuffled slices of the
training rows, whichever split you choose.

## 6. Comparing the models

Each run compares up to 17 models, or 30 with `--thorough` (one more with TabPFN installed). The full list is
in the [README](https://github.com/pranay-obla/plainml#models), and `plainml models` shows what's installed.

A do-nothing baseline is scored the same way as the models. It always predicts the class shares or the
average. If the best model barely beats it (by less than 0.02 on a score such as F1, or 2% on an error such as
RMSE), or if the best ROC-AUC is under 0.6 or the best R² under 0.05, plainml tells you the columns say little
about the target.

**Models that are skipped.** A model that can't suit the data is left out, with the reason printed:

| Model | Limit |
|---|---|
| Nearest neighbours, gradient boosting (the older scikit-learn version) | 200,000 rows |
| Support vector machine | 20,000 rows |
| Theil-Sen, kernel ridge | 10,000 rows |
| Gaussian process | 2,000 rows |
| TabPFN | 10,000 rows and 10 classes; a GPU above 1,000 rows |
| Poisson and Tweedie regression | targets of zero or more |
| Gamma regression | targets above zero |

**Ensembles.** The best models, up to ten, are mixed into a weighted average. plainml keeps each model's
predictions for the rows it didn't train on, then builds the mix one step at a time: it adds whichever model
improves the score most, and the same model can be added again. This is greedy ensemble selection, over 25
rounds. A model's weight is how often it was added, and the leaderboard lists every share. The mix is chosen
on the same folds it's scored on, so its cross-validated score is slightly flattering. The test rows play no
part in choosing it, and their score is the fair one.

With `--thorough`, the top three models are also stacked: a simple model learns how much to trust each one.

**Overfitting.** Each model is also scored on the rows it trained on. A large gap between that and its
cross-validated score is flagged in the leaderboard.

**Picking the winner.** The best cross-validated score wins. Ties go to the steadier model, then the faster.

### Metrics

| Task | Ranked by | Also reported |
|---|---|---|
| Classification | F1, averaged over the classes so rare ones count | accuracy, balanced accuracy, precision, recall, ROC-AUC, log loss |
| Regression | RMSE, the typical error in the target's units | MAE, R², and MAPE when the target has no zeros |
| Multi-label | F1 over all the yes/no decisions | macro F1, exact-match accuracy, Hamming loss, precision, recall |
| Multi-output regression | R² | RMSE, MAE |

`--metric` changes the ranking. It accepts the names above and common short forms such as `auc`, `acc` and
`logloss`.

### Imbalanced classes

When a class is rare, a model can score well by ignoring it. For F1, balanced accuracy, precision and
recall, `--balance auto` gives rare classes more weight. For log loss, ROC-AUC and accuracy it doesn't,
because the weights distort the probabilities: on 23 imbalanced tables they made log loss worse on 20, ROC-AUC
on 19 and accuracy on 21.

`--balance weights` forces the weights, `--balance smote` creates synthetic rows for the rare classes (with
the `imbalance` extra), and `--balance none` does neither. SMOTE runs inside each fold, so synthetic rows
never reach the scoring rows.

For yes/no problems with weighted classes, plainml also tunes the decision threshold. The model then says
"yes" at the probability that gives the best metric, which is often well under 50% when "yes" is rare.
`--threshold on` or `off` overrides this.

## 7. Time and memory

**Time.** With `--time-budget 5m`, plainml aims to finish everything within about five minutes, including
retraining, explaining and saving.

- From 4,000 training rows, each slow model is timed on a sample first and skipped if it wouldn't finish. The
  boosted models (histogram gradient boosting, XGBoost, LightGBM, CatBoost) go first, since they usually win
  on tables of that size, then the simple models, and the slowest last.
- A model that runs over anyway is stopped.
- Retraining should be done by 85% of the budget, which leaves the rest for explaining and saving.
- At least one model is always trained, however short the budget.

Pressing Ctrl-C once has a similar effect: plainml finishes with the models it has. Pressing it again quits.

**Memory.** Cross-validation trains several copies of a model at once, and on a large table that can need more
memory than the computer has. Above 20,000 rows, plainml estimates what each model needs and stays within half
the computer's memory (or half the container's limit in Docker). It trains fewer folds at once when they
wouldn't all fit, replaces training processes that are holding on to a lot of memory, and gives a fold a fresh
process of its own when only one fits. A random forest, extra trees or bagging model that would take more than
a third of that allowance is skipped, and the message says how much it would need.

The estimates lean high on purpose, so on some large tables plainml uses fewer cores than it could have and
gets through fewer models in the same time. Set `PLAINML_MEMORY_GB` to allow more, or less:

```bash
PLAINML_MEMORY_GB=24 plainml train big.csv -t target
```

## 8. Testing and explaining the winner

The winner is trained on the training rows and scored on the held-out rows. Those are the numbers to quote.
Then plainml looks at how it reaches its answers:

- **Permutation importance** is how much the score drops when a column is shuffled. It uses up to 2,000 test
  rows and is kept to about 90 seconds for slow models.
- **Effect curves** show the average prediction as one column moves across its usual range, for the six most
  important columns. They're the source of sentences like *"Higher support_calls → 'yes' more likely (24% →
  38%)"*.
- **Calibration** compares the probabilities with what happened. Of the rows given "70%", about 70% should
  turn out positive. The report shows the curve, the Brier score and the average gap: up to 3% is well
  calibrated, up to 8% roughly calibrated, and more is poorly calibrated.

`--calibrate` corrects the probabilities, with Platt scaling below 1,000 training rows and isotonic regression
from there up.

These describe patterns in the data. They don't show causes: changing a column in real life won't necessarily
change the outcome.

To explain a single prediction (`plainml explain MODEL DATA --row 3`), plainml changes each column of that row
to its typical value, one at a time, and reports how far the prediction moves. `--shap` adds SHAP values,
with the `explain` extra.

Finally the winner is retrained on all rows (`--no-refit` skips this) and saved.

## 9. What's saved

```
runs/20260925-125240_churn/
  model.joblib             the model, preprocessing included; accepts raw rows
  report.html              the report (self-contained, works offline)
  model_card.md            a one-page summary: data, scores, drivers, caveats, how to use it
  leaderboard.csv          every model's cross-validated scores
  importance.csv           which columns mattered
  holdout_predictions.csv  test rows with actual and predicted values
  evaluation.json          the numbers behind the report's charts
  run.json                 settings, scores, library versions, data fingerprint, timings
  config.yaml              rerun with: plainml train --config .../config.yaml
```

`--save-all` saves every model as well as the best, and `--zip` adds a zip of the folder.

With `--private`, the report, run folder and model keep only file names, column names and summary numbers: no
example rows, raw values or data paths. Column names and category names can still give something away, so read
the report before you send it.

## 10. Predicting

`plainml predict` applies exactly the preparation the model was trained with. It adds a `predicted_…` column,
a confidence for classification (the probability of the answer it gave), and one column per class with
`--proba`.

- Missing columns are treated as blank, with a warning. `--strict` makes them an error.
- Extra columns are carried through to the output and otherwise ignored.
- From 30 rows, the new data is compared with the training data, and you're warned if it looks clearly
  different.
- `--chunk-size 200000` streams a local CSV, TSV or Parquet file that's too big for memory, that many rows at
  a time.
- Model files depend on library versions. If yours differ from the ones a model was saved with, plainml says
  which, and prints the `pip install` command that fixes it.

## Drift

A saved model carries a summary of each training column: shares per tenth of the range for numbers, the 50
most common values for categories, the first and last date. No rows are stored.

`plainml drift MODEL DATA` compares new data with that summary. You can also compare two data files. The
measure is the population stability index (PSI):

| PSI | Meaning |
|---|---|
| under 0.1 | stable |
| 0.1 to 0.25 | a moderate shift |
| over 0.25 | a major shift |

A column also counts as moderately shifted when more than 5% of its values fall outside what was seen in
training (outside the range, new categories, or dates beyond the training period), and as a major shift above
20%. A change in the share of blanks is measured too. That and the training period are how dates are judged, and
for free text it's the only check.

Columns are listed by how much the model relies on them, and the overall verdict follows the important ones. No
labels are needed. When you do have labels, `plainml evaluate` is the better check, since it compares actual
scores.

## Cleaning

`plainml clean` writes a tidy copy and lists every change it made. By default it:

- trims spaces from names and cells
- turns placeholders such as `n/a`, `null`, `?`, `-` and `unknown` into real blanks
- removes empty rows and columns, and duplicate rows
- converts numbers and dates stored as text
- unifies capitalisation, so `Paris` and `PARIS` become one value
- removes ID and constant columns, and rows with no target

`--impute` fills blanks with the median or the most common value, leaving dates alone. `--outliers clip` pulls
extreme numbers in to the 1.5×IQR limits and `--outliers remove` drops those rows, unless that would lose more
than 10% of the data. `--encode` one-hot encodes categories for tools that need numbers. `--dry-run` shows the
changes without saving.

You don't need to clean before training. `plainml train` does its own preparation.

## Tuning

`plainml tune` takes the best three models of a run (`--top`) and tries 30 settings for each (`--trials`),
using Optuna's TPE search when the `tune` extra is installed and random search otherwise. It uses the same
folds as the original run and scores the default settings on them too, so the before and after can be
compared. The defaults stay on the leaderboard, and they win if tuning didn't help. `--timeout` needs Optuna.

## Clustering

`plainml cluster` tries K-Means, agglomerative clustering (up to 15,000 rows), Gaussian mixtures and HDBSCAN,
plus K-Medoids (up to 5,000 rows) with the `cluster` extra. Each runs with 2 to 10 groups unless you set `-k`,
except HDBSCAN, which finds the number itself. The clearest separation wins, measured by silhouette score on up
to 5,000 rows.

Groups are numbered from the largest. Each is described by up to three things that set it apart, such as
"higher spend (+1.8 sd)" or "mostly region = north (62% vs 25% overall)". Rows that HDBSCAN can't place are
labelled -1, for noise. `plainml predict` assigns new rows to the same groups. Clustering needs at least 10
rows, and it always finds something, so check that the groups make sense before acting on them.

## Anomaly detection

`plainml anomaly` runs Isolation Forest, Local Outlier Factor, a robust distance from the median and, up to
10,000 rows, a One-Class SVM. Each detector's scores are turned into percentiles and averaged, so a score of
0.99 means the row is more unusual than about 99% of the training rows.

The most unusual 5% are flagged unless you set `--contamination`. That share is a choice, not a finding: with no
labels, plainml can rank rows but can't know how many are really wrong. If some known cases are marked, pass
that column with `--label`, and each detector is scored against them and the best one kept. Every flagged row
comes with the one or two values that are most out of the ordinary. At least 20 rows are needed.

## Forecasting

`plainml forecast` puts the series on a regular calendar, from minutes to years, and fills the gaps. Several
rows on one date are added up (`--agg mean` or `last` changes that). It then builds features from recent
values, values a season ago, rolling averages and the calendar.

The models are ridge regression, random forest, histogram gradient boosting, and LightGBM and XGBoost when
installed. Two simple rules always run beside them: "same as last period" and "same as last season". If a rule
wins, that's your forecast.

Each model is backtested. It forecasts up to three past windows, each time using only the data before that
window, and the average error decides the winner. The 80% range comes from those errors and never narrows as it
looks further ahead.

| Data | Default horizon | Season |
|---|---:|---:|
| minutes | 60 | 60 |
| hours | 48 | 24 |
| days | 30 | 7 |
| business days | 20 | 5 |
| weeks | 12 | 52 |
| months | 12 | 12 |
| quarters | 4 | 4 |
| years | 3 | none |

- `--group store` forecasts each store separately, for up to 500 groups. The model type is chosen on the eight
  largest, using an error relative to "same as last period" so that big stores don't drown out small ones. Each
  series then gets a fitted model of its own.
- `--inputs promo,price` adds columns you know in advance. Rows after the last known target value hold the
  plans, in the same file or in a `--future` file. Without them the last values are carried forward, with a
  warning.
- `--country US` adds public holidays and the days on either side, with the `forecast` extra.

At most the latest 10,000 periods are used. The report also puts trend, seasonality, and the effect of inputs
and holidays into words.

## Ranking columns

`plainml importance` runs up to 19 methods and combines their ranks:

| Family | Methods |
|---|---|
| Filters, which judge one column at a time | mutual information*, F-test*, rank correlation*, chi-squared, variance |
| Model-based | random forest*, extra trees, gradient boosting, L1*, linear coefficients |
| Model-agnostic | permutation*, drop-column, SHAP |
| Searches over sets of columns | RFE*, forward selection, backward selection, exhaustive search, Boruta*, stability selection |

The eight marked * run by default. `--methods all` runs the lot. Variance doesn't vote, because it ignores the
target.

Tree importances are corrected against shuffled copies of each column, since trees otherwise favour columns
with many values. The slow searches run on the best-ranked columns only: 40 for drop-column, 30 for forward and
backward selection, 10 for exhaustive search. At most 20,000 rows are used, and 2,000 for the searches.

A curve shows the score with the top 1, 2, 3… columns. plainml recommends the fewest that score about as well
as the best number, within a small margin or the scores' own wobble. Columns that repeat each other, with a rank
correlation of 0.9 or more, are listed together. `plainml select` does the same without saving a run, and `-o`
writes a smaller file.

## The two neural networks

**PyTorch** (`torch` extra) is a multi-layer perceptron: blocks of Linear, BatchNorm, ReLU and Dropout, 128
units wide and two blocks deep before tuning. It's trained with AdamW for up to 200 passes, stopping early when
a 15% validation slice stops improving, and keeps the best weights. It runs with `--thorough` or `--models
torch`.

**TabPFN** (`tabpfn` extra) was pretrained on millions of made-up tables. It reads your training rows and
predicts from them in one pass, and joins every run it's suited to. plainml uses the TabPFN-2 weights, which
are free to use and need no account. Built with PriorLabs-TabPFN.

## Environment variables

| Variable | What it does |
|---|---|
| `PLAINML_MEMORY_GB` | how much memory training may use (default: half the computer's) |
| `PLAINML_API_KEY` | the key `plainml serve` and deployed images ask for |
| `PLAINML_WEB_TOKEN` | the access token for `plainml web` |
| `PLAINML_TORCH_DEVICE` | `cuda` or `mps` to train the PyTorch network on a GPU |
| `PLAINML_TORCH_THREADS` | CPU threads for PyTorch (default: 1, which avoids a deadlock on macOS) |
| `PLAINML_MLFLOW_EXPERIMENT` | the MLflow experiment name (default: `plainml`) |
| `MLFLOW_TRACKING_URI` | the MLflow server to log to |
| `PLAINML_DEBUG` | show full error tracebacks, like `--debug` |
| `NO_COLOR` | plain text output, like `--no-color` |

## Limitations

- Everything runs in memory on one machine. For very large files, train on a sample (`--sample 200000`) with
  `--quick`, and predict with `--chunk-size`.
- Accuracy falls behind the strongest tools on tables with many classes, on very large tables with a short time
  budget, and where a column has hundreds of values that matter. The [benchmark](benchmark.md) has the numbers.
- Free text gets word counts. It doesn't use a language model, so meaning, word order and languages other than
  English are handled poorly.
- Images, audio and video aren't supported.
- Forecasting uses machine-learning models and simple rules. It doesn't include classical models such as ARIMA
  or exponential smoothing.
- The website runs one job at a time and keeps its job list in memory. Restarting it stops a running job, and so
  does reloading the page in the in-browser version. Finished runs are saved.
- The in-browser version uses one CPU core and takes files up to 200 MB.
- ONNX export covers scikit-learn models without free-text columns. XGBoost, LightGBM, CatBoost, ensembles and
  models trained with SMOTE can't be exported.
- Model files are pickles. Only load ones you trust, because loading one can run code.
