"""Staying inside the computer's memory and the user's time budget on large data."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

import plainml
from plainml import resources, training
from plainml.errors import PlainMLError
from plainml.registry import REGISTRY


def big_table(rows: int = 25_000, classes: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(rows, 6)), columns=list("abcdef"))
    signal = frame["a"] + frame["b"] * frame["c"] + rng.normal(scale=0.5, size=rows)
    frame["label"] = pd.qcut(signal, classes, labels=[f"c{i}" for i in range(classes)]).astype(str)
    return frame


def context(frame: pd.DataFrame, **options: object) -> training.Context:
    built = training.TrainOptions.build(report=False, **options)
    return training.prepare(frame, "label", built)


def test_memory_is_known_and_can_be_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PLAINML_MEMORY_GB", raising=False)
    assert 1e8 < resources.memory_limit() < resources.total_memory() < 1e14
    monkeypatch.setenv("PLAINML_MEMORY_GB", "3")
    assert resources.memory_limit() == 3e9


def test_forest_estimate_is_close_to_the_real_size() -> None:
    frame = big_table(classes=12)
    ctx = context(frame, n_jobs=2, cv=3)
    estimate = training.forest_size(ctx, REGISTRY["rf"])
    train, _ = ctx.splits[0]
    model = training.build_estimator(ctx, REGISTRY["rf"]).set_params(model__n_estimators=6)
    model.fit(ctx.X_train.iloc[train], ctx.y_train.iloc[train])
    trees = model.named_steps["model"].estimators_
    real = sum(t.tree_.node_count * (64 + 8 * 12) for t in trees) * 300 / 6
    assert real <= estimate < 2.5 * real  # leans high, but not wildly


def test_fewer_folds_train_at_once_when_memory_is_short(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = context(big_table(), n_jobs=4, cv=4)
    assert ctx.cv_jobs == 4
    monkeypatch.setenv("PLAINML_MEMORY_GB", "16")
    assert training.fold_jobs(ctx) == 4
    monkeypatch.setenv("PLAINML_MEMORY_GB", "0.004")
    candidate = training.Candidate("histgb", "x")
    assert training._too_big(ctx, REGISTRY["histgb"], candidate) == ""
    assert candidate.cv_jobs == 1
    assert training._build_for(ctx, candidate).n_jobs == 4  # the one fold gets every core


def test_estimates_know_that_time_ordered_folds_grow() -> None:
    frame = big_table(1_200)
    frame["day"] = pd.date_range("2020-01-01", periods=len(frame))
    ctx = context(frame, time="day", cv=3)
    average, most = ctx.fold_rows
    assert [len(train) for train, _ in ctx.splits] == [240, 480, 720]
    assert (average, most) == (480, 720)
    # retraining on all the rows takes longer than the average fold did
    candidate = training.Candidate("tree", "x", fit_seconds=1.0)
    assert training._refit_seconds(ctx, candidate) == pytest.approx(2 * (1 + 1_200 / 960))


def test_many_classes_are_scored_on_the_same_fair_sample(monkeypatch: pytest.MonkeyPatch) -> None:
    frame = big_table(6_000, classes=6)
    frame.loc[frame.index[:5], "label"] = "rare"
    whole = context(frame, cv=3).splits
    monkeypatch.setattr(training, "SCORE_CELLS", 7 * 500)
    ctx = context(frame, cv=3)
    for (train, test), (all_train, all_test) in zip(ctx.splits, whole, strict=True):
        assert np.array_equal(train, all_train)  # only the scoring is sampled
        assert 500 <= len(test) < 520 and set(test) <= set(all_test)
        assert set(ctx.y_train.iloc[test]) == set(ctx.y_train.iloc[all_test])
    assert ctx.splits is ctx.splits


def test_a_forest_too_big_for_memory_is_skipped_and_the_rest_train(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PLAINML_MEMORY_GB", "0.5")
    result = plainml.train(
        big_table(classes=8), target="label", models=["rf", "nb", "lda"], cv=3, verbose=False
    )
    board = result.leaderboard.set_index("key")
    assert board.loc["rf", "status"] == "skipped"
    assert "GB of memory" in board.loc["rf", "note"]
    assert board.loc["nb", "status"] == "ok"


def test_only_a_forest_too_big_for_memory_says_why(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PLAINML_MEMORY_GB", "0.1")
    with pytest.raises(PlainMLError, match="GB of memory"):
        plainml.train(big_table(), target="label", models=["rf"], cv=3, verbose=False)


def test_something_is_trained_even_when_everything_looks_too_slow() -> None:
    result = plainml.train(
        big_table(), target="label", models=["gbm", "nb"], cv=3, time_budget=0.5, verbose=False
    )
    assert (result.leaderboard["status"] == "ok").sum() >= 1
    assert result.best_key in ("gbm", "nb")


def test_the_final_ensemble_uses_every_core() -> None:
    """Members share the cores between folds, but retraining runs one model at a time."""
    ctx = context(big_table(), n_jobs=3, cv=3, metric="log_loss")
    assert ctx.build.n_jobs == 1
    keys = ["baseline", "rf", "lightgbm", "lda"]
    specs = [REGISTRY[k] for k in keys if REGISTRY[k].available]
    candidates = training.run_candidates(ctx, specs)
    ensemble = next(c for c in candidates if c.key == "ensemble")
    if ensemble.status != "ok":
        pytest.skip(ensemble.note)
    params = training._final_template(ctx, ensemble).get_params()
    cores = {k: v for k, v in params.items() if k.endswith("model__n_jobs") and v is not None}
    assert cores and set(cores.values()) == {3}


def test_time_left_shrinks_with_the_budget() -> None:
    ctx = context(big_table(2_000), time_budget=100.0)
    ctx.started = time.time() - 50
    assert training._time_left(ctx) == pytest.approx(50, abs=1)
    assert training._time_left(ctx, 0.4) == 0
    ctx.options.time_budget = None
    assert training._time_left(ctx) == float("inf")
