"""The weighted ensemble: greedy selection on fold predictions, scored without retraining."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import get_scorer
from sklearn.model_selection import cross_validate

import plainml
from plainml import training
from plainml.ensembling import POOL, Replay, pool_size, select
from plainml.metrics import SafeScorer
from plainml.registry import REGISTRY


def test_selection_weights_the_better_model_and_mixes_complementary_ones() -> None:
    truth = [pd.Series(["a", "b", "a", "b"])]
    good = [np.array([[0.9, 0.1], [0.2, 0.8], [0.8, 0.2], [0.3, 0.7]], dtype=np.float32)]
    bad = [np.array([[0.5, 0.5]] * 4, dtype=np.float32)]
    scorer = get_scorer("neg_log_loss")
    classes = np.array(["a", "b"])
    assert select({"good": good, "bad": bad}, truth, scorer, "classification", classes) == {
        "good": 1
    }
    # each is wrong where the other is right, so the mix beats both
    left = [np.array([[0.9, 0.1], [0.6, 0.4], [0.9, 0.1], [0.6, 0.4]], dtype=np.float32)]
    right = [np.array([[0.4, 0.6], [0.1, 0.9], [0.4, 0.6], [0.1, 0.9]], dtype=np.float32)]
    weights = select({"left": left, "right": right}, truth, scorer, "classification", classes)
    assert set(weights) == {"left", "right"}
    # out of time before trying anything
    members = {"left": left, "right": right}
    assert select(members, truth, scorer, "classification", classes, stop=0.0) == {}


def test_replay_scores_like_the_model_it_stands_for() -> None:
    proba = np.array([[0.7, 0.3], [0.2, 0.8], [0.4, 0.6]])
    replay = Replay(np.array(["no", "yes"]), proba)
    assert replay.predict(None).tolist() == ["no", "yes", "yes"]
    y = pd.Series(["no", "yes", "no"])
    assert get_scorer("roc_auc")(replay, None, y) == pytest.approx(1.0)


def test_pool_shrinks_on_huge_data() -> None:
    assert pool_size(1_000, 3) == POOL
    assert 3 <= pool_size(50_000_000, 20) < POOL


@pytest.mark.parametrize(
    ("dataset", "metric", "keys"),
    [
        ("iris", "log_loss", ["baseline", "lda", "nb", "rf", "tree"]),
        ("diabetes", "rmse", ["baseline", "linear", "lasso", "rf", "knn"]),
    ],
)
def test_ensemble_score_matches_retraining_it(
    dataset: str, metric: str, keys: list[str], iris_csv: Path, diabetes_csv: Path
) -> None:
    """The mix is scored from kept predictions; retraining it on the same folds must agree."""
    path, target = (iris_csv, "species") if dataset == "iris" else (diabetes_csv, "target")
    options = training.TrainOptions.build(metric=metric, cv=3, n_jobs=1, report=False)
    ctx = training.prepare(path, target, options)
    candidates = training.run_candidates(ctx, [REGISTRY[k] for k in keys])
    ensemble = next(c for c in candidates if c.key == "ensemble")
    if ensemble.status == "skipped":
        pytest.skip(ensemble.note)
    assert ensemble.status == "ok", ensemble.note
    assert len(ensemble.weights) >= 2 and ensemble.members == list(ensemble.weights)
    result = cross_validate(
        ensemble.template,
        ctx.X_train,
        ctx.y_train,
        cv=ctx.splits,
        scoring=SafeScorer(ctx.metric.scorer()),
    )
    retrained = ctx.metric.display(float(np.mean(result["test_score"])))
    assert ensemble.scores[ctx.metric.key] == pytest.approx(retrained, rel=1e-4)
    # only the models good enough to be mixed keep their predictions
    kept = [c for c in candidates if c.fold_predictions is not None]
    assert all(not c.baseline for c in kept)


@pytest.mark.parametrize("by", ["group", "time"])
@pytest.mark.parametrize(("target", "metric"), [("label", "log_loss"), ("value", "rmse")])
def test_the_mix_respects_group_and_time_folds(by: str, target: str, metric: str) -> None:
    """Group and time folds are ready-made lists, and time folds don't score every row."""
    rng = np.random.default_rng(0)
    rows = 360
    frame = pd.DataFrame(rng.normal(size=(rows, 4)), columns=list("abcd"))
    frame["shop"] = [f"s{i % 24:02d}" for i in range(rows)]
    frame["day"] = pd.date_range("2025-01-01", periods=rows)
    signal = frame["a"] + frame["b"] * frame["c"] + rng.normal(scale=0.7, size=rows)
    frame["value"] = signal
    frame["label"] = pd.qcut(signal, 3, labels=["low", "mid", "top"]).astype(str)
    frame = frame.drop(columns="label" if target == "value" else "value")
    column = {"group": "shop", "time": "day"}[by]
    options = training.TrainOptions.build(metric=metric, cv=3, report=False, **{by: column})
    ctx = training.prepare(frame, target, options)
    keys = ["lda", "nb", "rf", "knn"] if target == "label" else ["linear", "tree", "rf", "knn"]
    candidates = training.run_candidates(ctx, [REGISTRY[k] for k in keys])
    ensemble = next(c for c in candidates if c.key == "ensemble")
    assert ensemble.status == "ok", ensemble.note
    for train, test in ctx.splits:
        if by == "group":
            shops = frame.loc[ctx.X_train.index, "shop"]
            assert not set(shops.iloc[train]) & set(shops.iloc[test])
        else:
            days = ctx.X_train["day"]
            assert days.iloc[train].max() < days.iloc[test].min()
    result = cross_validate(
        ensemble.template,
        ctx.X_train,
        ctx.y_train,
        cv=ctx.cv,
        scoring=SafeScorer(ctx.metric.scorer()),
    )
    retrained = ctx.metric.display(float(np.mean(result["test_score"])))
    assert ensemble.scores[ctx.metric.key] == pytest.approx(retrained, rel=1e-4)


def test_weights_are_saved_and_the_ensemble_predicts(iris_csv: Path) -> None:
    result = plainml.train(
        iris_csv,
        target="species",
        metric="log_loss",
        models=["lda", "nb", "rf", "tree"],
        cv=3,
        verbose=False,
    )
    row = result.leaderboard.set_index("key").loc["ensemble"]
    if row["status"] != "ok":
        pytest.skip(row["note"])
    assert row["model"].startswith("Ensemble (weighted, ")
    assert "%" in row["note"]
    info = json.loads((result.run_dir / "run.json").read_text())
    if info["best"]["key"] == "ensemble":
        assert sum(info["best"]["weights"].values()) >= 2
        out = plainml.predict(result.run_dir, pd.read_csv(iris_csv))
        assert out["confidence"].between(0, 1).all()


def test_ensemble_leaves_out_models_too_slow_for_the_time_budget(diabetes_csv: Path) -> None:
    options = training.TrainOptions.build(metric="mae", cv=3, n_jobs=1, report=False)
    ctx = training.prepare(diabetes_csv, "target", options)
    keys = ["baseline", "linear", "svm", "knn", "rf", "extratrees", "gbm"]
    candidates = training.run_candidates(ctx, [REGISTRY[k] for k in keys])
    ranked = [
        c
        for c in training.rank(candidates, ctx.metric)
        if c.status == "ok" and not c.baseline and c.key in keys
    ]
    free = training.weighted_ensemble(ctx, ranked)
    assert len(free.members) >= 3  # otherwise there's nothing to leave out
    slow = free.members[0]
    next(c for c in ranked if c.key == slow).fit_seconds = 1e6
    ctx.options.time_budget = 60.0
    ctx.started = time.time()
    capped = training.weighted_ensemble(ctx, ranked)
    assert capped.status == "skipped" or slow not in capped.members
