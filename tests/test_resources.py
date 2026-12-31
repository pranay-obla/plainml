"""Staying inside the computer's memory and the user's time budget on large data."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.utils.parallel import delayed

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


@pytest.mark.parametrize("jobs", [3, 1])
def test_a_running_model_is_stopped_when_time_runs_out(jobs: int) -> None:
    ctx = context(big_table(), n_jobs=3, cv=3, time_budget=10.0)
    ctx.started = time.time() - 6.5  # 2 s until models have to be done, at 85% of the budget
    candidate = training.Candidate("rf", "Random Forest")
    start = time.perf_counter()
    with pytest.raises(training.OutOfTime):
        folds = [delayed(time.sleep)(60) for _ in range(ctx.folds)]
        training._run_folds(ctx, candidate, jobs, folds, [training.Candidate("nb", "x")])
    assert time.perf_counter() - start < 15
    assert candidate.seconds > 0


def test_a_model_out_of_time_is_skipped_and_the_rest_still_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def out_of_time(*args: Any) -> None:
        raise training.OutOfTime

    monkeypatch.setattr(training, "_run_folds", out_of_time)
    result = plainml.train(
        big_table(2_000), "label", models=["nb", "tree"], cv=3, time_budget=600, verbose=False
    )
    board = result.leaderboard.set_index("key")
    assert board.loc["nb", "status"] == "ok"  # the first model is never cut off
    assert board.loc["tree", "status"] == "skipped" and "out of time" in board.loc["tree", "note"]
    assert result.best_key == "nb"


def test_sizing_up_a_slow_model_is_quick(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = context(big_table(), time_budget=100.0)
    grown = []

    def fit_seconds(estimator: Any, X: Any, y: Any) -> float:
        grown.append(estimator.get_params()["model__n_estimators"])
        return grown[-1] * 0.5

    monkeypatch.setattr(training, "_fit_seconds", fit_seconds)
    model = training.build_estimator(ctx, REGISTRY["rf"])
    assert training._trial_seconds(ctx, REGISTRY["rf"], model, None, None) == 150
    assert grown == [15]  # all 300 trees would have taken 150 s
    ctx.options.time_budget = 100_000.0
    assert training._trial_seconds(ctx, REGISTRY["rf"], model, None, None) == 150
    assert grown == [15, 15, 300]  # affordable: measured properly


def test_no_retraining_when_time_is_up(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(training, "GRACE_SECONDS", 0.0)

    def run_info(budget: float | None) -> dict[str, Any]:
        run = plainml.train(
            big_table(2_000),
            "label",
            models=["nb"],
            cv=3,
            time_budget=budget,
            out_dir=tmp_path,
            verbose=False,
        )
        info: dict[str, Any] = json.loads((run.run_dir / "run.json").read_text())
        return info

    late, full = run_info(0.01), run_info(None)
    assert any("No time was left to retrain" in n for n in late["notes"])
    assert late["best"]["refit_rows"] < 2_000 == full["best"]["refit_rows"]


def test_boosted_models_train_first_when_time_is_short() -> None:
    ctx = context(big_table(6_000), models=None, cv=3, time_budget=600.0)
    keys = ["baseline", "rf", "nb", "histgb"]
    trained = training.run_candidates(ctx, [REGISTRY[k] for k in keys])
    assert [c.key for c in trained if c.key in keys] == ["baseline", "histgb", "nb", "rf"]


def test_workers_stop_before_the_final_model_trains() -> None:
    from joblib.externals.loky import reusable_executor

    ctx = context(big_table(), n_jobs=2, cv=2, models=["tree"])
    training.run_candidates(ctx, [REGISTRY["tree"]])
    pool = reusable_executor._executor
    assert pool is not None and pool._flags.shutdown and not pool._processes


def test_workers_that_hold_much_memory_are_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    ctx = context(big_table(), n_jobs=2, cv=2)
    stops: list[int] = []
    monkeypatch.setattr(training, "_stop_workers", lambda ctx: stops.append(1))
    candidate = training.Candidate("tree", "x", cv_jobs=2)
    candidate.template = training.build_estimator(ctx, REGISTRY["tree"])
    monkeypatch.setenv("PLAINML_MEMORY_GB", "1000")
    training.cross_validate_candidate(ctx, candidate)
    assert len(stops) == (sys.platform == "win32")  # Windows can't say, so it always replaces them
    monkeypatch.setenv("PLAINML_MEMORY_GB", "0.01")
    training.cross_validate_candidate(ctx, candidate)
    assert len(stops) == 1 + (sys.platform == "win32")


def test_one_fold_at_a_time_still_trains_in_another_process() -> None:
    ctx = context(big_table(), n_jobs=2, cv=2)
    assert ctx.cv_jobs == 2
    parallel = training.Parallel(n_jobs=1, return_as="generator")
    processes = list(training._each_fold(ctx, parallel, 1, [delayed(os.getpid)()] * 3))
    # each in a new one, because the last one keeps its memory
    assert len({os.getpid(), *processes}) == 4


def test_baseline_scores_the_same_without_preparing_the_columns() -> None:
    ctx = context(big_table(2_000), n_jobs=1, cv=3)
    spec = REGISTRY["baseline"]
    quick = training.Candidate("baseline", "x", baseline=True)
    full = training.Candidate("baseline", "x")
    for candidate in (quick, full):
        candidate.template = training.build_estimator(ctx, spec)
        training.cross_validate_candidate(ctx, candidate, keep_predictions=True)
    assert quick.scores == full.scores
    assert quick.train_score == full.train_score
