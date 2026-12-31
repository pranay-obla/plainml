<h1 align="center">plainml</h1>

<p align="center">
  <b>Machine learning in plain English.</b><br>
  From a spreadsheet to a trained, explained, deployable model in one command, or one click.
</p>

<p align="center">
  <a href="https://plainml.vercel.app"><b>Try it in your browser</b></a> ·
  <a href="https://plainml.vercel.app/docs/">Documentation</a> ·
  <a href="https://pypi.org/project/plainml/">PyPI</a>
</p>

<p align="center">
  <a href="https://pypi.org/project/plainml/"><img src="https://img.shields.io/pypi/v/plainml?color=blue&label=pypi" alt="PyPI version"></a>
  <a href="https://pypi.org/project/plainml/"><img src="https://img.shields.io/pypi/pyversions/plainml" alt="Python versions"></a>
  <a href="https://github.com/pranay-obla/plainml/actions/workflows/ci.yml"><img src="https://github.com/pranay-obla/plainml/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/pranay-obla/plainml/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
</p>

<p align="center"><img src="https://raw.githubusercontent.com/pranay-obla/plainml/main/assets/train.svg" alt="plainml train output: data checks, models compared, the best one explained and saved" width="900"></p>

Point plainml at a CSV (or Excel, Parquet, JSON, a link or a database) and name the column you want to
predict. It works out whether that's classification or regression, checks the data for problems, compares up
to 17 models fairly (30 with `--thorough`, including an optional PyTorch network), explains the winner in plain
English, and saves it with an HTML report and a model card. The saved model can make predictions, run as an
API, go into a Docker image or be exported to ONNX.

plainml also forecasts, finds groups and unusual rows, ranks columns with 19 importance methods, cleans data
and watches for drift. If you'd rather click, `plainml web` opens a local website where you drag in a file,
choose what to find out, and download the results you need.

## Contents

[Why plainml](#why-plainml) · [Install](#install) · [Quickstart](#30-second-quickstart) ·
[The website](#the-website) · [What it can do](#what-it-can-do) · [Models](#models) ·
[Reports and model cards](#reports-and-model-cards) · [Commands](#commands) · [Examples](#examples) ·
[Deploying](#deploying) · [Trust and privacy](#trust-and-privacy) · [Python API](#python-api) ·
[How it works](#how-it-works) · [How plainml compares](#how-plainml-compares) · [Development](#development)

## Why plainml

plainml is for people who have a real, messy spreadsheet and a question about it, whether or not they know
machine learning. It also tells you when the answer isn't worth trusting.

- You don't write code or prepare the data. Blank cells, prices stored as text (`"$1,200"`), dates, free-text
  notes and ID columns are handled for you, and a saved model prepares new data in exactly the same way.
- Scores are meant to hold up. Models are ranked by cross-validation, the winner is checked on rows it never
  saw, and everything is compared with a do-nothing baseline. You're warned about likely data leaks,
  imbalanced classes, overfitting, unreliable probabilities, and data that can't predict the target.
- Results come with an explanation, such as *"Higher support_calls → 'yes' more likely (24% → 38%)"*. You see
  which columns matter, and why any single prediction came out the way it did.
- It covers the work around the model too: profiling, cleaning, tuning, predicting, watching for drift,
  serving and deploying, as well as forecasting, clustering, anomaly detection and feature importance.
- There are four ways in: a website, a guided mode that asks questions, one-line commands, and a Python API.
- Everything runs on your machine with no account. `--private` keeps raw data values out of reports and saved
  files, so you can share a result without sharing the data.

## Install

```bash
pip install plainml
```

It needs Python 3.10 or newer and works on Linux, macOS and Windows. The basic install has every scikit-learn
model, Excel files, forecasting, clustering, anomaly detection, reports and SQLite. Optional extras add more:

| Extra | Adds |
|---|---|
| `boost` | XGBoost, LightGBM and CatBoost models |
| `tune` | Smarter hyperparameter search with Optuna |
| `explain` | SHAP explanations and SHAP importance |
| `imbalance` | SMOTE oversampling for rare classes |
| `web` | `plainml web`, the website |
| `serve` | `plainml serve`, a REST API (FastAPI) |
| `onnx` | `plainml export` to ONNX |
| `forecast` | Public holidays as forecasting features |
| `formats` / `fast` | Parquet and databases / faster loading of big files (polars) |
| `all` | Everything above |
| `torch` | A PyTorch neural network (not in `all`, since it's large) |
| `tabpfn` | TabPFN, a pretrained model for small tables (not in `all`, since it brings in PyTorch) |
| `mlflow` | Logging runs to MLflow, and MLflow model export (not in `all`) |
| `cluster` | K-Medoids clustering (not in `all`: no prebuilt wheels for recent Pythons) |

```bash
pip install "plainml[all]"          # or pick: pip install "plainml[web,boost]"
```

If you install only one extra, make it `boost`: on most tables the boosted models are among the best. When a
command needs an extra you don't have, it tells you which one to install.

## 30-second quickstart

The repository ships with example datasets in [`examples/`](https://github.com/pranay-obla/plainml/tree/main/examples)
(installed with plainml too: `plainml.datasets.path("churn")` gives a copy's path):

```bash
plainml train examples/churn.csv --target churned
```

That prints a leaderboard and a plain-English summary, and saves a run folder such as
`runs/20260925-125240_churn/` with the model, `report.html`, `model_card.md` and more. Then predict on any
file with the same columns:

```bash
plainml predict latest examples/churn.csv -o predictions.csv
```

Your own file works the same way. It can be CSV, TSV, Excel, Parquet, JSON or Feather, compressed or not, a
link, or a database:

```bash
plainml train sales.xlsx --sheet 2026 -t revenue
plainml train https://example.com/data.csv -t outcome
plainml train sqlite:///shop.db --table orders -t returned
```

If you're not sure where to start, run `plainml` on its own. This guided mode lists the data files in the
folder, asks what you want to do (train, profile, predict, clean, cluster, find unusual rows, forecast, rank
columns or open the website), and lets you choose between a quick, standard or thorough run.

## The website

```bash
pip install "plainml[web]"
plainml web
```

1. Drag in a file, or click one of six example datasets. You see every column's type and a preview of the
   rows. An example also fills in the task and settings that suit it.
2. Pick a task: predict a column, forecast, find groups, find unusual rows, rank columns, check drift, profile
   or clean. The main options are up front and the rest are under *More options*.
3. Watch it run, with a progress bar and a live log.
4. Read the results: headline numbers, the main findings in plain English, a 3D view you can turn (every model
   side by side, which columns matter, customer groups, unusual rows or forecast lanes), and the full report.
5. Download what you need. Every file the run produced has its own Download button, and tables can be
   previewed first.

<p align="center"><img src="https://raw.githubusercontent.com/pranay-obla/plainml/main/assets/web.png" alt="The plainml website: a finished run with headline scores, key findings in plain English, a 3D view of every model's score against the baseline, the report and its files" width="900"></p>

The **Runs** page lists everything you've run, from the website or the command line. **Predict** uses any saved
model on a new upload. The site works in light and dark mode and on phones.

It only listens on your own machine, and it turns away requests that come from other websites. To share it on a
network, add a token: `plainml web --host 0.0.0.0 --token change-me`. Uploads can be up to 500 MB, or more with
`--max-upload-mb`.

You can try it at [plainml.vercel.app](https://plainml.vercel.app) with nothing to install: click an example
dataset and press Run. That version runs plainml inside your browser, so your data never leaves your computer.
The first visit downloads about 50 MB of Python libraries.

You can host that version yourself. `plainml web --export site` writes it as static files, which Vercel, GitHub
Pages or a Hugging Face Static Space will serve for free. See the
[hosting guide](https://plainml.vercel.app/docs/hosting/) and the
[website guide](https://plainml.vercel.app/docs/website/).

## What it can do

| Task | Command | What you get |
|---|---|---|
| Predict a column | `plainml train` | Classification (yes/no or several classes), regression, multi-label and multi-output. Models compared, the winner explained and saved |
| Forecast | `plainml forecast` | Backtested forecasts with an 80% range. One per store/product (`--group`), with planned inputs like promotions (`--inputs`) and public holidays (`--country`) |
| Find groups | `plainml cluster` | K-Means, agglomerative, Gaussian mixtures and HDBSCAN compared; each group described by what sets it apart |
| Find unusual rows | `plainml anomaly` | Isolation Forest, LOF, One-Class SVM and a robust distance combined into one score, with a reason for each flagged row |
| Rank the columns | `plainml importance` | Up to 19 importance methods, a consensus ranking, how many columns you actually need, and redundant groups |
| Check for drift | `plainml drift` | Which columns have shifted since training (PSI per column), weighted by how much the model relies on them |
| Understand the data | `plainml profile` / `clean` | Column types, gaps and warnings; a cleaned copy |
| Improve a model | `plainml tune` | Hyperparameter search (Optuna or random search) with a fair before/after comparison |
| Use a model | `plainml predict` / `explain` / `evaluate` | Predictions (also for files too big for memory), explanations of single rows, scores on new labelled data |
| Ship it | `plainml serve` / `deploy` / `export` | A REST API, a Docker image, or ONNX / MLflow files |

## Models

`plainml models` lists every model, which tasks it handles, and whether it's installed.

| Tier | Classification | Regression |
|---|---|---|
| **Every run** | Logistic regression, ridge, KNN, naive Bayes, SVM, decision tree, random forest, extra trees, gradient boosting, histogram gradient boosting, MLP, LDA, XGBoost†, LightGBM†, CatBoost†, TabPFN§ | Linear, ridge, lasso, elastic net, KNN, SVM, decision tree, random forest, extra trees, gradient boosting, histogram gradient boosting, MLP, Bayesian ridge, Huber, XGBoost†, LightGBM†, CatBoost†, TabPFN§ |
| **With `--thorough`** | QDA, AdaBoost, bagging, SGD, linear SVM, Gaussian process, PyTorch network‡ | AdaBoost, bagging, SGD, linear SVM, Gaussian process, Theil-Sen, RANSAC, Poisson, Gamma, Tweedie, kernel ridge, PLS, PyTorch network‡ |
| **Ensembles** | A weighted mix of the best models (every run); the top 3 stacked (with `--thorough`) | Same |

† with the `boost` extra. ‡ with the `torch` extra. § with the `tabpfn` extra, on up to 10,000 rows.

- Every model is compared with a do-nothing baseline (the class shares, or the average).
- `--quick` runs only the fast models; `--models rf,lightgbm` or `--exclude svm` choose exactly.
- Naming a `--thorough` model runs it without the others (`--models torch`).
- Models that can't suit the data are skipped with the reason shown. Poisson regression needs a target
  that's never negative, for example, and slow models are skipped on large data: support vector machines above
  20,000 rows, nearest neighbours above 200,000.
- The weighted mix picks from up to ten models and often wins. The leaderboard shows each model's share.
- `--time-budget 10m` aims to finish everything in about that long. Ctrl-C stops early and keeps
  the models trained so far.
- Above 20,000 rows, plainml estimates how much memory each model needs and stays within half of what the
  computer has. `PLAINML_MEMORY_GB` changes that.

### The PyTorch network

`pip install "plainml[torch]"` adds a multi-layer perceptron for tables:

- Blocks of Linear, BatchNorm, ReLU and Dropout, narrowing layer by layer.
- Trained with AdamW (weight decay) on mini-batches, with early stopping on a validation split, keeping
  the best weights.
- Classification uses cross-entropy (class-weighted for rare classes). Regression uses Huber loss on
  standardised targets.
- It behaves like any scikit-learn model, so cross-validation, ensembles, tuning (width, depth, dropout,
  learning rate, weight decay), saving, `predict`, `serve` and `deploy` all work with it.
- It trains on the CPU by default. Set `PLAINML_TORCH_DEVICE=cuda` or `mps` for a GPU.

On spreadsheet-style data, gradient boosting usually wins. The network helps most inside ensembles.

### TabPFN

`pip install "plainml[tabpfn]"` adds a network that was pretrained on millions of made-up tables. It doesn't train on your data in the usual way: it reads your training rows and predicts from them
in one pass, and on small tables it is often the most accurate model there is.
- plainml uses TabPFN-2, whose weights are free to use (Apache 2.0, with attribution) and download without
  an account. Newer TabPFN versions need a Prior Labs account and are for non-commercial use.
- It runs on up to 10,000 rows and 10 classes. It needs a GPU (NVIDIA, or Apple silicon) above 1,000
  rows; without one, it's skipped with the reason shown.
- The weights (about 70 MB) download on first use, and a saved model is about 35 MB.

Built with PriorLabs-TabPFN.

## Reports and model cards

Every run writes a self-contained `report.html` that works offline, in light and dark mode and on a phone.
For a trained model, it has:

- the model comparison, with the baseline
- results on the test rows: a confusion matrix, ROC and precision-recall curves and a calibration curve for
  classes, or predicted against actual for numbers
- what drives the predictions, as charts and sentences
- the data checks, and which columns were left out and why
- how to reproduce the run

Forecasts, clusters, anomalies, importance and drift get reports of their own.

<p align="center"><img src="https://raw.githubusercontent.com/pranay-obla/plainml/main/assets/report.png" alt="plainml HTML report: headline scores, plain-English summary, and a model comparison chart" width="800"></p>

Each trained model also gets a `model_card.md`, a page of plain Markdown for someone who wasn't there when the
model was trained. It says what the model predicts, the data it learned from, how well it does (for each class,
too), what drives it, its caveats, and how to use it. The "Intended use" section is left blank for you to fill
in.

A run folder holds these files:

| File | What's in it |
|---|---|
| `model.joblib` | the trained model, preparation included |
| `report.html` | the report |
| `model_card.md` | the summary to share |
| `leaderboard.csv` | every model's scores |
| `importance.csv` | how much each column matters |
| `holdout_predictions.csv` | the test rows, actual against predicted |
| `evaluation.json` | the numbers behind the charts |
| `run.json` | settings, scores, library versions and the data's fingerprint |
| `config.yaml` | the settings, ready to rerun |

## Commands

| | Command | What it does |
|---|---|---|
| **Start here** | `plainml train DATA -t COLUMN` | Train and compare models; save the best with a report |
| | `plainml profile DATA` | Column types, gaps and warnings, without training |
| | `plainml clean DATA -o clean.csv` | Fix blanks, text numbers, dates, duplicates, capitalisation… |
| Use a model | `plainml predict MODEL DATA` | Predictions on new rows (`MODEL` can be `latest`) |
| | `plainml evaluate MODEL DATA` | Score on new labelled data and compare with training time |
| | `plainml explain MODEL [DATA] [--row N]` | What the model relies on, in plain English |
| | `plainml drift MODEL DATA` | Has new data drifted from what the model learned on? |
| | `plainml report RUN` | Rebuild and open a run's HTML report |
| **Improve** | `plainml tune [RUN]` | Hyperparameter search on the best models |
| | `plainml importance DATA -t COLUMN` | Rank columns with up to 19 methods and a consensus |
| | `plainml select DATA -t COLUMN` | Keep only the columns that matter |
| **Other problems** | `plainml cluster DATA` | Find groups of similar rows, and describe them |
| | `plainml anomaly DATA` | Find unusual rows and say why they're unusual |
| | `plainml forecast DATA -t COLUMN` | Forecast a value over time, with a range |
| **Deploy and share** | `plainml web` | The website: upload, run anything, download results |
| | `plainml serve MODEL` | A REST API with docs at `/docs` |
| | `plainml deploy MODEL` | A ready-to-build Docker image for the API; `--go` makes one without Python |
| | `plainml export MODEL` | ONNX (for C#, Java, JavaScript, C++…) or MLflow |
| **Housekeeping** | `plainml runs` / `compare` / `models` / `init` | List, compare and prune runs; list models; write a config |

These work with every command: `--quiet` prints only errors, `--no-color` prints plain text, and `--debug` shows
full error tracebacks. They go before the command's name, as in `plainml --quiet train …`.

Every command has examples in `plainml COMMAND --help`, and the [command reference](https://plainml.vercel.app/docs/commands/) lists
every option.

## Examples

```bash
# Regression, ranked by mean absolute error, fast models only
plainml train examples/house_prices.csv -t price --metric mae --quick

# Choose the models, cap the time, ignore a column, use SMOTE for rare classes
plainml train examples/churn.csv -t churned --models rf,lightgbm,xgboost --time-budget 5m --drop region --balance smote

# Several yes/no targets at once (multi-label)
plainml train data.csv -t is_spam,is_urgent

# Every model, including the extras and a stacked ensemble, with honest probabilities
plainml train examples/churn.csv -t churned --thorough --calibrate

# Several rows per customer: test on customers the model hasn't met
plainml train visits.csv -t churned --group customer_id

# Rows build up over time: test on the latest ones
plainml train sales.csv -t revenue --time date

# See what cleaning would change, without saving anything
plainml clean raw.xlsx --impute --dry-run

# Squeeze more accuracy out of the last run
plainml tune latest --trials 50

# Which columns matter? Random forest importance, RFE, Boruta, SHAP... and a consensus
plainml importance examples/churn.csv -t churned --methods all

# Why did row 3 get its prediction?
plainml explain latest new_customers.csv --row 3

# Customer segments, suspicious payments, next month's sales
plainml cluster examples/customers.csv --drop member_id
plainml anomaly examples/transactions.csv --label is_fraud
plainml forecast examples/daily_sales.csv -t units_sold --horizon 30

# One forecast per store, using planned promotions and public holidays
plainml forecast examples/store_sales.csv -t sales --group store --inputs promo --country US --horizon 14

# How does the model do on new data where the answer is known?
plainml evaluate latest march_labelled.csv --report march.html

# Has this month's data drifted from what the model learned on?
plainml drift latest this_month.csv

# Predict a file too big for memory, 200,000 rows at a time
plainml predict latest huge.csv -o predictions.csv --chunk-size 200000

# Tidy up: keep only the 10 newest runs
plainml runs --prune --keep 10
```

A walkthrough of every example dataset is in [examples/README.md](https://github.com/pranay-obla/plainml/blob/main/examples/README.md).

## Deploying

### A REST API

`plainml serve MODEL` starts a FastAPI server:

| Endpoint | |
|---|---|
| `POST /predict` | Send rows as JSON (`{"rows": [{...}, ...]}`), get predictions and probabilities back |
| `POST /forecast` | For forecast models: `{"horizon": 30}`, optionally `"groups": [...]` |
| `GET /` | What the model is, the columns it expects, and an example request |
| `GET /health` | A health check |
| `GET /docs` | Interactive documentation where you can try requests |

Add `--api-key SECRET` (or set `PLAINML_API_KEY`) and every request except `/health` and `/docs` needs the
header `X-API-Key: SECRET`.

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
     -d '{"rows": [{"age": 42, "plan": "pro"}]}'
```

A request can hold up to 100,000 rows. Columns you leave out are treated as blank, and the answer lists them.

### A Docker image

`plainml deploy MODEL` writes a folder you can build and run anywhere containers run
(Cloud Run, App Runner, Azure Container Apps, Fly.io, Kubernetes…):

```bash
plainml deploy latest -o deploy/churn
docker build -t churn deploy/churn
docker run -p 8000:8000 -e PLAINML_API_KEY=change-me churn
```

The folder holds:

- the model and its model card
- a slim Dockerfile that runs as a non-root user, with a health check
- `requirements.txt`, pinned to the exact library versions the model was trained with (only the ones it
  needs)
- a README with the commands to build, run and call it

If you installed plainml from a checkout rather than PyPI, the folder also bundles a plainml wheel, so the
build doesn't need PyPI.

### A Docker image without Python

Add `--go` and the image holds only a small Go server and the model:

```bash
plainml deploy latest --go -o deploy/churn
docker build -t churn deploy/churn
docker run -p 8000:8000 -e PLAINML_API_KEY=change-me churn
```

- The same `GET /`, `GET /health` and `POST /predict`, with the same answers. Only `/docs` is missing.
- Docker compiles the server, so you don't need Go installed.
- The model is written out as plain numbers, so opening it can't run code the way a pickle can. Made-up rows
  and Python's answers for them go with it. The server checks itself on those rows, in the build and at every start, and stops
  if it disagrees.
- Measured on one model, a random forest of 300 trees, on an Apple silicon Mac: a 7.6 MB image instead of
  535 MB, answering 0.1 seconds after `docker run` instead of 1.5, with the same answers on 2,000 rows.
- It covers classification and regression with one target, for every model except nearest neighbours,
  AdaBoost, Gaussian processes, kernel ridge, quadratic discriminant analysis, PyTorch and TabPFN. For
  those, and for forecasts, clusters and anomalies, use the Python image.

### ONNX and MLflow

`plainml export MODEL` writes ONNX for C#, Java, JavaScript or C++, and checks it against the original model. A
`.json` file beside it lists the inputs the model expects. It covers scikit-learn models without free-text
columns, so retrain with something like `--models rf,linear --no-ensemble` if the winner is a boosted model or an
ensemble. `--format mlflow` saves an MLflow model, and `plainml train --mlflow` logs runs to your
MLflow tracking server.

### Hosting the website

The [hosting guide](https://plainml.vercel.app/docs/hosting/) covers
putting the website online:

- In the visitor's browser, free: on Vercel, next to the docs (`vercel.json` builds both), or on a Hugging Face
  Static Space.
- On a server: on any container host, using the Dockerfile in
  [`hosting/docker/`](https://github.com/pranay-obla/plainml/tree/main/hosting/docker).

## Trust and privacy

A random test set flatters a model when rows come in sets (several per customer) or build up over time.
`--group COLUMN` and `--time COLUMN` test on customers, or days, the model never saw, and plainml suggests them
when a column looks like it needs one.

The report shows whether "70% sure" really means right 70% of the time, with a reliability curve, the Brier
score and the average gap. `--calibrate` corrects probabilities that are off.

A saved model remembers what its training data looked like, as summary numbers. `plainml predict` warns when new
rows look clearly different, and `plainml drift` shows which columns moved and how much that matters.

With `--private` (on `train`, `cluster`, `anomaly` and `importance`), the report, run folder and model keep only
file names, column names and summary numbers. Example rows, raw values and data paths are left out.

Saved models record their library versions, and plainml explains how to fix a mismatch. Only load model files
you trust: loading a joblib or pickle file can run code. Security problems can be reported privately, as
[SECURITY.md](https://github.com/pranay-obla/plainml/blob/main/SECURITY.md) explains.

## Python API

Everything the command line does is available from Python and notebooks:

```python
import plainml

result = plainml.train("examples/churn.csv", target="churned", quick=True)
print(result.best_model, result.cv_score)
result.leaderboard  # a DataFrame (renders as a table in Jupyter)

predictions = plainml.predict(result.run_dir, "new_customers.csv", proba=True)
why = plainml.explain(result.run_dir)
print(why.sentences)

groups = plainml.cluster("examples/customers.csv", drop=["member_id"])
forecast = plainml.forecast("examples/daily_sales.csv", "units_sold", horizon=30)
ranked = plainml.feature_importance("examples/churn.csv", "churned", methods=["rf", "rfe", "boruta"])
drift = plainml.check_drift(result.run_dir, "this_month.csv")
```

Saved models are ordinary scikit-learn objects that accept raw rows (strings, blanks and all):

```python
import joblib, pandas as pd

model = joblib.load("runs/20260925-125240_churn/model.joblib")
model.predict(pd.read_csv("new_customers.csv"))
```

See the [Python API guide](https://plainml.vercel.app/docs/python-api/).

## Reproducible runs

Each run saves its settings, library versions and a fingerprint of the data. Rerun it exactly with:

```bash
plainml train --config runs/20260925-125240_churn/config.yaml
```

or start your own commented config with `plainml init`.

## How it works

1. Profile. Each column is classified as number, category, date, free text, ID or constant. IDs and constants
   are set aside, and you get warnings about leaks, imbalance, heavy blanks and tiny datasets.
2. Split. 20% of rows are held out as a final test set that no model sees while models are chosen.
   `--group customer_id` tests on customers no model has seen, and `--time date` tests on the latest rows.
3. Compare. Every model runs inside the same pipeline, which:
   - fills blanks, and flags which cells were blank
   - scales numbers
   - one-hot encodes categories
   - turns text into TF-IDF word features
   - splits dates into parts

   Each model is scored with 5-fold cross-validation next to the baseline. Rare classes get weights (or SMOTE)
   when that helps your metric, and imbalanced yes/no problems also get a tuned decision threshold. The best
   models are then mixed into a weighted ensemble.
4. Check and explain. The winner is scored on the held-out rows, checked for calibration and overfitting, and
   explained with permutation importance and effect curves.
5. Save. The winner is retrained on all rows and saved with its preparation, the report, the model card and a
   summary of the training data for drift checks.

Every rule and limit, including the ones for forecasting, importance and drift, is in [How it works](https://plainml.vercel.app/docs/how-it-works/).

## How plainml compares

plainml isn't the only way to get a model without writing much code. It puts understanding a result ahead of the
last bit of accuracy. It's free, runs on your machine, needs no account, and says what it found in plain
English.

How close does it get? [The benchmark](https://github.com/pranay-obla/plainml/blob/main/docs/benchmark.md)
runs it against AutoGluon, CatBoost and LightGBM on 65 public datasets, with five minutes per run:

- On 38 datasets of 500 to 20,000 rows, plainml came second to AutoGluon's best preset. It got 99.1% of that
  preset's improvement over a do-nothing baseline on the median dataset, in 35 seconds of training instead of about
  300. It beat AutoGluon's medium preset on 28 of the 38, CatBoost's defaults on 28 and LightGBM's on 34.
- On 27 datasets of 20,001 to 1,000,000 rows, both AutoGluon presets were clearly better, and plainml was about
  level with CatBoost's defaults (15 wins, 12 losses). It finished all 27, but lost badly on a few with many classes
  or hundreds of thousands of rows.

| | Use it from | Runs where | Main strength | Where plainml differs |
|---|---|---|---|---|
| plainml | Command line, guided mode, website, Python | Your machine | Explained results for the whole workflow | |
| [PyCaret](https://github.com/pycaret/pycaret) | Python / notebooks | Your machine | Low-code workflow with many models and tasks | plainml adds a CLI, a website and plain-English findings, and needs no code |
| [AutoGluon](https://auto.gluon.ai/) | Python | Your machine | Top accuracy through heavy stacking | AutoGluon's best preset usually scores higher; plainml explains more and has a CLI and a website ([benchmark](https://github.com/pranay-obla/plainml/blob/main/docs/benchmark.md)) |
| [MLJAR AutoML](https://github.com/mljar/mljar-supervised) | Python | Your machine | Markdown reports for every model | plainml also covers forecasting, drift, clustering and deployment, with a website |
| [H2O AutoML](https://h2o.ai/platform/h2o-automl/) | Python, R, web UI (Flow) | Your machine or a cluster | Scales to very large data | plainml is a single pip install with no Java, aimed at newcomers |
| [Orange](https://orangedatamining.com/), [KNIME](https://www.knime.com/) | Desktop app | Your machine | Visual drag-and-drop workflows | plainml chooses the steps, so there's nothing to wire together |
| DataRobot, Dataiku, cloud AutoML (Vertex AI, SageMaker Canvas, Azure) | Web platform | Their servers or your company's | Enterprise features: governance, monitoring, teams | plainml is free and local; your data doesn't leave your machine |

Single-purpose tools also do parts of this well: [ydata-profiling](https://github.com/ydataai/ydata-profiling)
for profiling, [Evidently](https://www.evidentlyai.com/) for drift, [Prophet](https://facebook.github.io/prophet/)
and [StatsForecast](https://github.com/Nixtla/statsforecast) for forecasting, and
[mlxtend](https://rasbt.github.io/mlxtend/) and [BorutaPy](https://github.com/scikit-learn-contrib/boruta_py)
for feature selection.

### When to use something else

- AutoGluon, when accuracy is all that matters, or on tables with many classes or hundreds of thousands of rows.
- H2O, for data that doesn't fit on one machine.
- PyCaret, if you work in notebooks and want to customise every step.
- An enterprise platform, when a team needs approvals, monitoring and access control.
- A deep-learning library, for images, audio, or text where meaning matters. plainml only counts words.

## Development

Contributions are welcome: [CONTRIBUTING.md](https://github.com/pranay-obla/plainml/blob/main/CONTRIBUTING.md)
explains how to report a bug and what a pull request needs. Everyone taking part follows the
[code of conduct](https://github.com/pranay-obla/plainml/blob/main/CODE_OF_CONDUCT.md). For help using plainml, see
[SUPPORT.md](https://github.com/pranay-obla/plainml/blob/main/SUPPORT.md).

```bash
git clone https://github.com/pranay-obla/plainml && cd plainml
pip install -e ".[all,dev]"
pre-commit install
pytest
```

The website is a Next.js app in `frontend/` (Node.js 20.9 or newer). Its built files ship inside the
package, so build them once in a source checkout:

```bash
cd frontend && npm ci && npm run build
```

While working on it, run `plainml web --no-browser` in one terminal and `npm run dev` in `frontend/` in
another: the dev site at http://localhost:3000 talks to the running plainml.

<details>
<summary>Where things live</summary>

| Path | What's there |
|---|---|
| `plainml/cli.py`, `wizard.py` | The command line and guided mode |
| `plainml/training.py`, `registry.py`, `deep.py` | Training, the model table, the PyTorch network |
| `plainml/preprocessing.py`, `schema.py`, `tasks.py`, `metrics.py` | Column types, preparation, task detection, metrics |
| `plainml/profiling.py`, `cleaning.py`, `io.py` | Data checks, cleaning, reading and writing files |
| `plainml/evaluation.py`, `explaining.py`, `tuning.py` | Test-set scoring and calibration, explanations, tuning |
| `plainml/forecasting.py`, `clustering.py`, `anomaly.py` | The other kinds of problem |
| `plainml/importance.py`, `drift.py` | Feature importance and drift |
| `plainml/predicting.py`, `serve.py`, `deploy.py`, `export.py`, `tracking.py` | Predicting, the API, Docker, ONNX, MLflow |
| `plainml/portable.py`, `goserver/` | Models written as plain numbers, and the Go server that runs them |
| `plainml/report.py`, `card.py`, `runs.py` | HTML reports, model cards, run folders |
| `plainml/web/` | The website's API server, job runner and in-browser backend |
| `frontend/` | The website itself (Next.js and React, 3D with three.js), built into `plainml/web/static/` |
| `tests/`, `docs/`, `examples/` | Tests, the documentation site, example datasets |
| `hosting/`, `vercel.json`, `.github/workflows/` | Hosting the website and docs, CI and releases |

</details>

CI runs the tests on every Python from 3.10 to 3.14 on Linux, macOS and Windows. It also tests with
every optional extra (PyTorch included), against the oldest supported library versions, and weekly
against the newest releases, so a library update can't silently break plainml.

Publishing a GitHub release sends the package to PyPI (see
[RELEASING.md](https://github.com/pranay-obla/plainml/blob/main/RELEASING.md)), and the documentation in
`docs/` can be hosted on Vercel or GitHub Pages.

## Author

[@pranay-obla](https://github.com/pranay-obla)

plainml grew out of [curdrice](https://github.com/AlmondBox-3996/curdrice), a hackathon project by
[@hrishitb](https://www.github.com/Hrishit-B), [@pranayobla](https://www.github.com/pranay-obla),
[@shrihari808](https://www.github.com/shrihari808) and [@ankitthomas](https://www.github.com/AlmondBox-3996).

Everyone who has added code is on the [contributors page](https://github.com/pranay-obla/plainml/graphs/contributors).
To cite plainml, use **Cite this repository** on GitHub, which reads
[CITATION.cff](https://github.com/pranay-obla/plainml/blob/main/CITATION.cff).

## Acknowledgements

Built on [scikit-learn](https://scikit-learn.org/), [pandas](https://pandas.pydata.org/),
[NumPy](https://numpy.org/), [Rich](https://github.com/Textualize/rich), [Click](https://click.palletsprojects.com/),
[questionary](https://github.com/tmbo/questionary) and [joblib](https://joblib.readthedocs.io/), with optional
[XGBoost](https://xgboost.ai/), [LightGBM](https://lightgbm.readthedocs.io/), [CatBoost](https://catboost.ai/),
[PyTorch](https://pytorch.org/), [Optuna](https://optuna.org/), [SHAP](https://shap.readthedocs.io/),
[imbalanced-learn](https://imbalanced-learn.org/), [FastAPI](https://fastapi.tiangolo.com/),
[skl2onnx](https://onnx.ai/sklearn-onnx/), [holidays](https://github.com/vacanza/holidays) and
[MLflow](https://mlflow.org/).

[MIT licensed](https://github.com/pranay-obla/plainml/blob/main/LICENSE). The website, which ships inside the package, also contains
fonts and JavaScript libraries by others. Their licences are in [licenses.txt](https://plainml.vercel.app/licenses.txt),
which comes with every copy.
