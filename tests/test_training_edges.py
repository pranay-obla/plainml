"""Training when something is off: bad options, thin data, a model that breaks, Ctrl-C."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import plainml
from plainml import training
from plainml.errors import PlainMLError
from plainml.training import TrainOptions

FAST: dict[str, Any] = {"models": ["nb", "tree"], "cv": 3, "verbose": False, "report": False}


def _table(rows: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=rows)
    return pd.DataFrame(
        {
            "x": x,
            "noise": rng.normal(size=rows),
            "price": np.exp(1 + 0.5 * x + rng.normal(0, 0.1, rows)),
            "kind": np.where(x + rng.normal(0, 0.4, rows) > 0, "up", "down"),
        }
    )


# --- options -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"cv": 1}, "at least 2"),
        ({"cv": 2.5}, "whole number"),
        ({"test_size": 0.01}, "between 0.05 and 0.5"),
        ({"test_size": 0.9}, "between 0.05 and 0.5"),
        ({"balance": "wieghts"}, "Did you mean 'weights'"),
        ({"threshold": "best"}, "--threshold must be"),
        ({"n_jobs": 0}, "--n-jobs can't be 0"),
        ({"group": "a", "time": "b"}, "not both"),
        ({"models": ["forrest"]}, "Unknown model"),
        ({"exclude": ["forrest"]}, "Unknown model"),
    ],
)
def test_bad_options_are_explained(options: dict[str, Any], message: str) -> None:
    with pytest.raises(PlainMLError, match=message):
        TrainOptions.build(**options)


def test_lists_can_be_written_as_text() -> None:
    options = TrainOptions.build(models="nb", exclude="svm", drop="a, b", keep=["c,d", "e"])
    assert options.models == ["nb"] and options.exclude == ["svm"]
    assert options.drop == ["a", "b"] and options.keep == ["c", "d", "e"]


# --- data that can't be used -----------------------------------------------------------------


def test_too_little_data_is_explained() -> None:
    with pytest.raises(PlainMLError, match="at least 10"):
        plainml.train(_table(8), "price", **FAST)
    with pytest.raises(PlainMLError, match="No usable input columns") as caught:
        plainml.train(_table()[["x", "kind"]], "kind", drop=["x"], **FAST)
    assert "--keep" in (caught.value.hint or "")
    with pytest.raises(PlainMLError, match="Which column"):
        plainml.train(_table(), None, **FAST)


def test_log_target_needs_positive_numbers() -> None:
    with pytest.raises(PlainMLError, match="only applies to regression"):
        plainml.train(_table(), "kind", log_target=True, **FAST)
    with pytest.raises(PlainMLError, match="no negative values"):
        plainml.train(_table(), "x", log_target=True, **FAST)


def test_log_target_predicts_in_the_original_units() -> None:
    frame = _table(300)
    result = plainml.train(
        frame, "price", log_target=True, models=["linear"], cv=3, verbose=False, report=False
    )
    predicted = result.predict(frame)["predicted_price"]
    assert (predicted > 0).all()
    assert np.median(np.abs(predicted / frame["price"] - 1)) < 0.15


def test_rows_without_a_time_are_left_out() -> None:
    frame = _table(150)
    frame["day"] = pd.date_range("2025-01-01", periods=150).astype(str)
    frame.loc[:4, "day"] = None
    result = plainml.train(frame, "kind", time="day", **FAST)
    info = plainml.load_run(result.run_dir).info
    assert info["split"]["method"] == "time"
    assert any("Left out 5 rows" in note for note in info["notes"])
    with pytest.raises(PlainMLError, match="can't be put in time order"):
        plainml.train(frame.assign(day=None), "kind", time="day", **FAST)


def test_balancing_is_ignored_for_numbers() -> None:
    result = plainml.train(_table(), "price", balance="weights", **{**FAST, "models": ["tree"]})
    notes = plainml.load_run(result.run_dir).info["notes"]
    assert any("only applies to classification" in note for note in notes)


# --- a run survives its parts ---------------------------------------------------------------------


def _break(monkeypatch: pytest.MonkeyPatch, key: str, error: BaseException) -> None:
    """Make one model raise ``error`` when it's trained."""
    real = training.cross_validate_candidate

    def cross_validate(ctx: Any, candidate: Any, **options: Any) -> Any:
        if candidate.key == key:
            raise error
        return real(ctx, candidate, **options)

    monkeypatch.setattr(training, "cross_validate_candidate", cross_validate)


def test_one_broken_model_doesnt_stop_the_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    _break(monkeypatch, "tree", RuntimeError("no luck today\nsecond line"))
    result = plainml.train(_table(), "kind", **FAST)
    board = result.leaderboard.set_index("key")
    assert board.loc["tree", "status"] == "failed" and board.loc["tree", "note"] == "no luck today"
    assert result.best_key == "nb"


def test_every_model_broken_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _break(monkeypatch, "nb", RuntimeError("no luck today"))
    with pytest.raises(PlainMLError, match="no luck today"):
        plainml.train(_table(), "kind", **{**FAST, "models": ["nb"]})


def test_ctrl_c_finishes_with_what_is_trained(monkeypatch: pytest.MonkeyPatch) -> None:
    _break(monkeypatch, "knn", KeyboardInterrupt())
    result = plainml.train(
        _table(), "kind", models=["nb", "knn", "tree"], cv=3, verbose=False, report=False
    )
    board = result.leaderboard.set_index("key")
    assert board.loc["knn", "note"] == "stopped by you"
    assert result.best_model and result.model_path.is_file()
    assert (board["status"] == "ok").sum() >= 2  # the baseline and what was already trained


def test_a_report_that_fails_keeps_the_model(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(*_: Any, **__: Any) -> None:
        raise RuntimeError("no ink")

    monkeypatch.setattr("plainml.report.write_report", fail)
    monkeypatch.setattr(training, "write_model_card", fail)
    result = plainml.train(_table(), "kind", models=["nb"], cv=3)
    output = capsys.readouterr().out
    assert "Couldn't write the HTML report" in output and "Couldn't write the model card" in output
    assert result.model_path.is_file() and len(result.predict(_table(20, seed=1))) == 20


def test_progress_runs_from_start_to_finish() -> None:
    seen: list[tuple[float, str]] = []
    plainml.train(_table(), "kind", progress=lambda share, text: seen.append((share, text)), **FAST)
    shares = [share for share, _ in seen]
    assert shares == sorted(shares) and shares[0] == 0.0 and shares[-1] == 1.0
    assert any("Decision Tree" in text for _, text in seen)


def test_the_same_seed_gives_the_same_scores() -> None:
    first, second = (plainml.train(_table(), "kind", seed=7, **FAST) for _ in range(2))
    columns = ["key", "f1", "accuracy"]
    pd.testing.assert_frame_equal(first.leaderboard[columns], second.leaderboard[columns])


def test_the_test_rows_are_never_trained_on(tmp_path: Path) -> None:
    """Held-out scores only mean something if those rows stayed out of training."""
    frame = _table(200).assign(row=np.arange(200) * 1.0)
    seen: list[set[float]] = []
    real = training.finalize

    def finalize(ctx: Any, *args: Any, **options: Any) -> Any:
        train, test = (set(part["row"]) for part in (ctx.X_train, ctx.X_test))
        seen.append(train & test)
        for fit, check in ctx.splits:
            assert not set(fit) & set(check)
        return real(ctx, *args, **options)

    training_finalize = pytest.MonkeyPatch()
    with training_finalize.context() as patch:
        patch.setattr(training, "finalize", finalize)
        plainml.train(frame, "kind", keep=["row"], **FAST)
    assert seen == [set()]
