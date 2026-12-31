# Python API

Everything the command line does is available as `plainml.<function>`, in scripts and notebooks. Functions print
progress like the command line, and `verbose=False` keeps them quiet.

Wherever a function takes data, you can pass a path, a link, a database address or a pandas DataFrame. Wherever it
takes a model, you can pass a `.joblib` path, a run folder, part of a run's name, `"latest"`, or a model you've
already loaded.

Errors caused by the input, such as a missing column or an unreadable file, raise `plainml.PlainMLError`. Its
`.message` says what went wrong and its `.hint` says what to do:

```python
try:
    plainml.train("churn.csv", target="chruned")
except plainml.PlainMLError as error:
    print(error.message, error.hint)
```

## Training

```python
result = plainml.train(
    "examples/churn.csv",  # path, URL, database URL, or a pandas DataFrame
    target="churned",  # or a list for multi-label / multi-output
    metric="roc_auc",  # any CLI option works as a keyword...
    models=["rf", "lightgbm"],
    time_budget="5m",
    drop=["customer_id"],
    verbose=False,
)
```

`train` accepts every `plainml train` option, with the same defaults:

| Options | What they control |
|---|---|
| `task`, `metric` | the kind of problem, and the score used to rank models |
| `models`, `exclude`, `quick`, `thorough`, `ensemble` | which models run |
| `cv`, `test_size`, `group`, `time`, `seed` | how rows are split for testing |
| `time_budget`, `n_jobs`, `sample` | how long it may take, how many cores, how many rows |
| `balance`, `threshold`, `calibrate`, `log_target` | rare classes, yes/no cut-off, probabilities, skewed targets |
| `drop`, `keep` | columns to leave out, or to use although they look like IDs |
| `refit`, `save_all`, `zip`, `report`, `out_dir`, `name` | what's saved, and where |
| `private`, `mlflow` | keep raw values out of saved files, and log to MLflow |
| `sheet`, `query`, `table`, `engine` | how the data is read |

It also takes `config="plainml.yaml"`, a file of options, and `progress=callback`, a function called with a
fraction from 0 to 1 and a message.

It returns a `TrainResult`:

| Attribute | |
|---|---|
| `best_model`, `best_key` | the winner's name and registry key |
| `cv_score`, `metric` | its cross-validated score on the ranking metric |
| `holdout_scores` | every metric on the held-out test rows |
| `leaderboard` | DataFrame of all models |
| `importance` | DataFrame of column importances |
| `model` | the fitted model (a scikit-learn estimator) |
| `profile` | data checks (`.issues`, `.columns_frame()`) |
| `run_dir`, `model_path`, `report_path` | where things were saved |
| `predict(data)` | shortcut for `plainml.predict(result.model, data)` |

## Using models

```python
plainml.predict(
    model, data, proba=False, strict=False, output=None, chunk_size=None
)  # -> DataFrame
plainml.check_drift("latest", "this_month.csv")  # -> DriftResult (.verdict, .drifted, .sentences)
plainml.evaluate(model, data, report=None)  # -> dict of scores
plainml.explain(model, data=None, row=None, use_shap=False)  # -> Explanation
model, meta = plainml.load_model("latest")
```

`predict` returns your rows with a `predicted_…` column added. Classifiers also get a `confidence` column, and a
`probability_…` column per class with `proba=True`. Clustering models add `cluster`, and anomaly models add
`anomaly_score` and `is_anomaly`. Forecast models return the forecast, with `horizon=` for its length. With
`chunk_size`, the file is streamed to `output` and only the first chunk is returned. `check_drift=False` turns off
the warning about unusual new rows.

`Explanation` has `.importance` (DataFrame), `.sentences` (plain English), `.effects`, `.shap` and, with
`row=`, `.row_headline` and `.row`. `DriftResult` has `.table`, one line per column.

A saved model is an ordinary scikit-learn estimator that takes raw rows, so you don't need plainml's functions to
use it (plainml does have to be installed):

```python
import joblib, pandas as pd

model = joblib.load("runs/20260925-125240_churn/model.joblib")
model.predict(pd.read_csv("new_customers.csv"))
```

## Data tools

```python
plainml.load_data("sales.xlsx", sheet="2026")
plainml.datasets.path("churn")  # -> Path to an example dataset that ships with plainml
plainml.profile("churn.csv", target="churned")  # -> Profile
plainml.clean("raw.csv", output="clean.csv", impute=True, outliers="clip")  # -> DataFrame
plainml.select_features("data.csv", "price", k=10)  # -> ranking DataFrame
ranked = plainml.feature_importance("data.csv", "price", methods=["rf", "rfe", "boruta", "shap"])
(
    ranked.table,
    ranked.selected,
    ranked.curve,
)  # consensus ranking, columns worth keeping, score by column count
```

## Other tasks

```python
plainml.tune("latest", trials=50, timeout="20m")  # -> TrainResult
plainml.cluster("customers.csv", k="2-8")  # -> ClusterResult (.labels, .descriptions)
plainml.detect_anomalies(
    "payments.csv", contamination=0.01
)  # -> AnomalyResult (.scores, .flags, .top)
plainml.forecast("sales.csv", "revenue", horizon=30)  # -> ForecastResult (.forecast, .insights)
plainml.forecast(  # one forecast per store, with planned promotions and public holidays
    "examples/store_sales.csv", "sales", group="store", inputs=["promo"], country="US", horizon=14
)
```

The other results work the same way. Each has a `.run_dir` and a `.report_path`:

| Result | Useful attributes |
|---|---|
| `ClusterResult` | `.k`, `.algorithm`, `.labels`, `.descriptions`, `.leaderboard`, `.model` |
| `AnomalyResult` | `.scores`, `.flags`, `.top`, `.leaderboard`, `.model` |
| `ForecastResult` | `.forecast`, `.insights` |
| `ImportanceResult` | `.table`, `.selected`, `.curve`, `.methods` |
| `DriftResult` | `.verdict`, `.drifted`, `.sentences`, `.table` |

## Runs

```python
plainml.list_runs()  # DataFrame of past runs
run = plainml.load_run("latest")
run.info, run.leaderboard, run.importance, run.load_model()
```

## Serving from your own app

```python
from plainml.serve import create_app  # needs the "serve" extra

app = create_app("runs/20260925-125240_churn", api_key="change-me")  # a FastAPI app
```

The website is a FastAPI app too. By default it answers only to this machine's own names, so list the names it's
reached by in `allowed_hosts` when you put it behind a domain:

```python
from plainml.web.server import create_app  # needs the "web" extra

app = create_app("runs", token="change-me", allowed_hosts=["plainml.example.com"])
```

Or write the in-browser version, static files that need no server:

```python
from plainml.web.static_site import export_static

export_static("site")  # the same as: plainml web --export site
```

## Sharing and deploying

```python
from plainml.card import write_model_card
from plainml.deploy import deploy
from plainml.tracking import export_mlflow, log_run  # needs the "mlflow" extra

write_model_card("runs/20260925-125240_churn")  # model_card.md (written automatically by train)
deploy("latest", output="deploy/churn")  # Dockerfile + pinned requirements + model
deploy("latest", output="deploy/churn-go", go=True)  # the same API without Python
log_run("runs/20260925-125240_churn", experiment="churn")
export_mlflow("latest", output="churn_mlflow")
```
