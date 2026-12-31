"""Train one system on one fold of one task, score it on that fold's test rows, print one JSON line."""

import argparse
import json
import os
import tempfile
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
TARGET = "__target__"
SEED = 42


def as_categories(train, test):
    """Text columns as categories, with the same categories on both sides."""
    train, test = train.copy(), test.copy()
    for c in train.columns:
        if not pd.api.types.is_numeric_dtype(train[c]):
            levels = pd.Index(train[c].dropna().astype(str).unique())
            train[c] = pd.Categorical(train[c].astype(object).map(str, na_action="ignore"), levels)
            test[c] = pd.Categorical(test[c].astype(object).map(str, na_action="ignore"), levels)
    return train, test


def baseline(X, y, kind, metric, limit):
    if kind == "regression":
        mean = float(y.mean())
        return lambda T: np.full(len(T), mean), None, "mean"
    shares = y.value_counts(normalize=True).sort_index()
    return lambda T: np.tile(shares.to_numpy(), (len(T), 1)), list(shares.index), "class shares"


def lightgbm(X, y, kind, metric, limit):
    import lightgbm as lgb

    # LightGBM rejects some punctuation in column names
    names = [f"c{i}" for i in range(X.shape[1])]
    reference = X
    A, _ = as_categories(X, X.head(1))
    cls = lgb.LGBMRegressor if kind == "regression" else lgb.LGBMClassifier
    model = cls(random_state=SEED, verbose=-1).fit(A.set_axis(names, axis=1), y)

    def predict(T):
        _, B = as_categories(reference, T)
        B = B.set_axis(names, axis=1)
        return model.predict(B) if kind == "regression" else model.predict_proba(B)

    return predict, None if kind == "regression" else list(model.classes_), "defaults"


def catboost(X, y, kind, metric, limit):
    import catboost as cb

    cats = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]

    def ready(T):
        T = T.copy()
        for c in cats:
            T[c] = T[c].astype(object).where(T[c].notna(), "missing").astype(str)
        return T

    cls = cb.CatBoostRegressor if kind == "regression" else cb.CatBoostClassifier
    model = cls(random_seed=SEED, verbose=0, allow_writing_files=False, cat_features=cats)
    model.fit(ready(X), y)
    if kind == "regression":
        return lambda T: model.predict(ready(T)), None, "defaults"
    return lambda T: model.predict_proba(ready(T)), [str(c) for c in model.classes_], "defaults"


def autogluon(X, y, kind, metric, limit, preset="medium_quality"):
    from autogluon.tabular import TabularPredictor

    folder = tempfile.mkdtemp()
    predictor = TabularPredictor(
        TARGET,
        problem_type={"roc_auc": "binary", "log_loss": "multiclass", "rmse": "regression"}[metric],
        eval_metric={"rmse": "root_mean_squared_error"}.get(metric, metric),
        path=folder,
        verbosity=0,
    ).fit(X.assign(**{TARGET: y}), presets=preset, time_limit=limit)
    if kind == "regression":
        return lambda T: predictor.predict(T).to_numpy(), None, predictor.model_best
    labels = [str(c) for c in predictor.class_labels]
    return (
        lambda T: predictor.predict_proba(T)[predictor.class_labels].to_numpy(),
        labels,
        predictor.model_best,
    )


def autogluon_best(X, y, kind, metric, limit):
    return autogluon(X, y, kind, metric, limit, preset="best_quality")


def plainml(X, y, kind, metric, limit):
    import plainml as pm
    from plainml.predicting import load_model, predict_proba_safe

    result = pm.train(
        X.assign(**{TARGET: y}),
        TARGET,
        task=kind,
        metric=metric,
        time_budget=limit,
        out_dir=tempfile.mkdtemp(),
        verbose=False,
    )
    folder, best = result.run_dir, result.best_model
    del result  # it holds the model too, and two big ones may not fit in memory
    fitted, _ = load_model(folder)
    if kind == "regression":
        return lambda T: np.asarray(fitted.predict(T), dtype=float).ravel(), None, best
    return lambda T: predict_proba_safe(fitted, T), [str(c) for c in fitted.classes_], best


SYSTEMS = {
    f.__name__: f for f in (baseline, lightgbm, catboost, plainml, autogluon, autogluon_best)
}
PACKAGE = {
    "autogluon": "autogluon.tabular",
    "autogluon_best": "autogluon.tabular",
    "baseline": "numpy",
}


def score(metric, y, p, labels, all_labels):
    from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

    if metric == "rmse":
        return {"rmse": float(np.sqrt(np.mean((y.to_numpy() - p) ** 2)))}
    full = np.zeros((len(y), len(all_labels)))  # a class missing from training gets 0
    for i, label in enumerate(labels):
        full[:, all_labels.index(label)] = p[:, i]
    out = {"accuracy": float(accuracy_score(y, np.array(all_labels)[full.argmax(1)]))}
    if metric == "roc_auc":
        out["roc_auc"] = float(roc_auc_score(y == all_labels[1], full[:, 1]))
    full = np.clip(full, 1e-15, 1)
    out["log_loss"] = float(log_loss(y, full / full.sum(1, keepdims=True), labels=all_labels))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", choices=SYSTEMS)
    parser.add_argument("task", type=int)
    parser.add_argument("fold", type=int)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--tasks-file", default="tasks.json")
    args = parser.parse_args()

    tasks = json.loads(Path(__file__).with_name(args.tasks_file).read_text())
    task = next(t for t in tasks if t["task"] == args.task)
    frame = pd.read_parquet(args.data / f"{args.task}.parquet")
    folds = np.load(args.data / f"{args.task}.npz")
    train = frame.iloc[folds[f"train{args.fold}"]].reset_index(drop=True)
    test = frame.iloc[folds[f"test{args.fold}"]].reset_index(drop=True)
    metric = (
        "rmse"
        if task["kind"] == "regression"
        else "roc_auc"
        if task["classes"] == 2
        else "log_loss"
    )

    X, y = train.drop(columns=TARGET), train[TARGET]
    start = time.perf_counter()
    predict, labels, detail = SYSTEMS[args.system](X, y, task["kind"], metric, args.limit)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    p = np.asarray(predict(test.drop(columns=TARGET)))
    predict_seconds = time.perf_counter() - start
    scores = score(
        metric, test[TARGET], p, labels, sorted(frame[TARGET].unique()) if labels else None
    )
    print(
        "RESULT "
        + json.dumps(
            {
                "system": args.system,
                # BENCH_VERSION labels plainml run from a source checkout rather than an install
                "version": (args.system == "plainml" and os.environ.get("BENCH_VERSION"))
                or version(PACKAGE.get(args.system, args.system)),
                "task": args.task,
                "name": task["name"],
                "fold": args.fold,
                "metric": metric,
                "score": scores[metric],
                "scores": scores,
                "fit_seconds": round(fit_seconds, 2),
                "predict_seconds": round(predict_seconds, 3),
                "detail": detail,
            }
        )
    )


if __name__ == "__main__":
    main()
