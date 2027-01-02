"""Forecasting at every time step (hours to years), and data that is thin, patchy or flat."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import plainml
from plainml import forecasting
from plainml.errors import PlainMLError
from plainml.forecasting import _infer_freq, _step_rmse, base_unit, build_series, periods_between

QUIET: dict[str, Any] = {"models": ["ridge"], "verbose": False, "report": False}


def _seasonal(freq: str, periods: int, season: int, start: str = "2015-01-01") -> pd.DataFrame:
    """A rising series whose first period of each season is half as high again."""
    steps = np.arange(periods)
    values = (100 + 2 * steps) * np.where(steps % season == 0, 1.5, 1.0)
    return pd.DataFrame({"when": pd.date_range(start, periods=periods, freq=freq), "sales": values})


@pytest.mark.parametrize(
    ("freq", "periods", "season"),
    [("h", 24 * 14, 24), ("D", 7 * 20, 7), ("MS", 12 * 8, 12), ("QS", 4 * 12, 4)],
)
def test_each_time_step_repeats_its_own_season(freq: str, periods: int, season: int) -> None:
    frame = _seasonal(freq, periods, season)
    result = plainml.forecast(frame, "sales", horizon=season, **QUIET)
    forecast = result.forecast
    expected = pd.date_range(frame["when"].iloc[-1], periods=season + 1, freq=freq)[1:]
    assert pd.DatetimeIndex(forecast["date"]).equals(pd.DatetimeIndex(expected))
    assert forecast["forecast"].idxmax() == 0  # the next season opens with its peak
    assert forecast["forecast"].iloc[0] > 1.3 * forecast["forecast"].iloc[1:].mean()
    assert any("is highest" in s for s in result.insights), result.insights
    assert freq == "h" or any("rising" in s for s in result.insights)  # two weeks is no trend


@pytest.mark.parametrize(("freq", "periods", "unit"), [("W", 120, "W"), ("YS", 30, "Y")])
def test_weeks_and_years(freq: str, periods: int, unit: str) -> None:
    frame = _seasonal(freq, periods, periods + 1, start="1990-01-01")
    result = plainml.forecast(frame, "sales", horizon=3, **QUIET)
    assert base_unit(result.model.plainml_meta_["freq"]) == unit
    assert len(result.forecast) == 3
    last = frame["sales"].iloc[-1]
    assert result.forecast["forecast"].iloc[-1] == pytest.approx(last + 6, rel=0.02)


@pytest.mark.parametrize(
    ("step", "expected"),
    [("1min", "min"), ("1h", "h"), ("1D", "D"), ("7D", "W"), ("30D", "M"), ("365D", "Y")],
)
def test_uneven_dates_get_the_nearest_step(step: str, expected: str) -> None:
    gaps = np.array([0, 1, 2, 3, 5, 6, 7, 8, 11, 12])  # some periods are missing
    dates = pd.DatetimeIndex(pd.Timestamp("2020-01-06") + gaps * pd.Timedelta(step))
    assert base_unit(_infer_freq(dates)) == expected


@pytest.mark.parametrize(
    ("offset", "unit", "periods"),
    [
        (pd.offsets.BMonthEnd(), "month", 12),
        (pd.offsets.BMonthBegin(), "month", 12),
        (pd.offsets.WeekOfMonth(week=2, weekday=4), "month", 12),
        (pd.offsets.BQuarterEnd(startingMonth=3), "quarter", 4),
        (pd.offsets.BYearEnd(month=12), "year", 3),
    ],
)
def test_working_day_calendars_are_months_not_days(offset: Any, unit: str, periods: int) -> None:
    """Month-end closing prices fall on working days; they're still monthly."""
    dates = pd.date_range("1985-01-01", periods=40, freq=offset)
    frame = pd.DataFrame({"when": dates, "close": 100 + np.arange(40.0)})
    result = plainml.forecast(frame, "close", **QUIET)
    evaluation = plainml.load_run(result.run_dir).evaluation
    assert evaluation["unit"] == unit and len(result.forecast) == periods
    assert result.forecast["date"].iloc[0] == dates[-1] + offset


def test_one_date_is_not_a_series() -> None:
    with pytest.raises(PlainMLError, match="at least 3 distinct dates"):
        _infer_freq(pd.DatetimeIndex(["2025-01-01", "2025-01-01"]))


def test_rows_on_the_same_date_are_combined() -> None:
    frame = pd.DataFrame(
        {"day": ["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-04"], "sales": [1, 3, 5, 9]}
    )
    for how, first in (("sum", 4.0), ("mean", 2.0), ("last", 3.0)):
        series, _, notes, _, _ = build_series(frame, "sales", "day", "D", how)
        assert series.tolist() == [first, 5.0, 7.0, 9.0]  # January 3 is filled in between
        assert any("combined them" in n for n in notes) and any("Filled 1" in n for n in notes)


def test_mistakes_are_explained(sales_csv: Path) -> None:
    cases: list[tuple[dict[str, Any], str]] = [
        ({"freq": "fortnightly"}, "Unknown frequency"),
        ({"agg": "median"}, "--agg must be"),
        ({"horizon": -2}, "at least 1"),
        ({"models": ["ridg"]}, "Did you mean 'ridge'"),
        ({"date": "dya"}, "Did you mean 'day'"),
    ]
    for options, message in cases:
        with pytest.raises(PlainMLError, match=message):
            plainml.forecast(sales_csv, "revenue", **{**QUIET, **options})
    words = pd.DataFrame({"day": pd.date_range("2025-01-01", periods=40), "note": ["hello"] * 40})
    with pytest.raises(PlainMLError, match="no numeric values"):
        plainml.forecast(words, "note", **QUIET)


def test_a_flat_series_is_forecast_flat() -> None:
    frame = pd.DataFrame({"day": pd.date_range("2025-01-01", periods=120), "stock": [50.0] * 120})
    result = plainml.forecast(frame, "stock", horizon=10, **QUIET)
    assert np.allclose(result.forecast["forecast"], 50.0)
    assert np.isfinite(result.forecast[["lower_80", "upper_80"]].to_numpy()).all()


def test_the_range_widens_past_the_tested_horizon(sales_csv: Path) -> None:
    result = plainml.forecast(sales_csv, "revenue", horizon=7, **QUIET)
    longer = plainml.predict(result.run_dir, horizon=30)
    width = (longer["upper_80"] - longer["lower_80"]).to_numpy()
    assert (np.diff(width) >= -1e-9).all() and width[-1] > width[6]


def test_step_errors_never_shrink() -> None:
    errors = np.array([[1.0, 9.0, 1.0, 1.0, 1.0, 1.0, 1.0], [1.0, 9.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
    steps = _step_rmse(errors)
    assert len(steps) == 7 and (np.diff(steps) >= 0).all()


def test_periods_between_counts_on_the_calendar() -> None:
    month = pd.tseries.frequencies.to_offset("MS")
    start, end = pd.Timestamp("2024-01-01"), pd.Timestamp("2025-03-01")
    assert periods_between(start, end, month) == 14
    assert periods_between(end, start, month) == -14
    assert periods_between(start, start, month) == 0


def test_a_model_that_fails_is_left_out(
    sales_csv: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    make = forecasting._make_regressor

    def broken(key: str, seed: int) -> Any:
        if key == "rf":
            raise RuntimeError("out of luck")
        return make(key, seed)

    monkeypatch.setattr(forecasting, "_make_regressor", broken)
    result = plainml.forecast(
        sales_csv, "revenue", horizon=7, models=["rf", "ridge"], report=False, verbose=True
    )
    assert "rf" not in set(result.leaderboard["key"]) and "ridge" in set(result.leaderboard["key"])
    assert "Random forest failed: out of luck" in capsys.readouterr().out


@pytest.mark.parametrize("key", ["lightgbm", "xgboost", "histgb", "rf"])
def test_tree_models_forecast_too(sales_csv: Path, key: str) -> None:
    if key in ("lightgbm", "xgboost"):
        pytest.importorskip(key)
    result = plainml.forecast(
        sales_csv, "revenue", horizon=7, models=[key], backtests=1, verbose=False, report=False
    )
    scores = result.leaderboard.set_index("key")["mae"]
    assert scores[key] < scores["naive"]


def test_short_groups_are_skipped_and_named_in_a_note(
    capsys: pytest.CaptureFixture[str],
) -> None:
    days = pd.date_range("2025-01-01", periods=80)
    frame = pd.concat(
        [
            pd.DataFrame({"day": days, "shop": "old", "sales": np.arange(80.0) + 10}),
            pd.DataFrame({"day": days[-4:], "shop": "new", "sales": [1.0, 2.0, 3.0, 4.0]}),
        ]
    )
    result = plainml.forecast(
        frame, "sales", group="shop", horizon=7, models=["ridge"], report=False
    )
    assert set(result.forecast["shop"]) == {"old"}
    assert "Skipped 1 group(s)" in capsys.readouterr().out
    with pytest.raises(PlainMLError, match="No group has enough history"):
        plainml.forecast(frame, "sales", group="shop", horizon=70, **QUIET)


def test_continuing_needs_enough_new_history(sales_csv: Path) -> None:
    result = plainml.forecast(sales_csv, "revenue", horizon=7, **QUIET)
    with pytest.raises(PlainMLError, match="periods of history to continue from"):
        plainml.predict(result.run_dir, pd.read_csv(sales_csv).tail(4))


def test_a_number_known_in_advance_is_explained() -> None:
    rng = np.random.default_rng(0)
    price = rng.uniform(5, 15, 150)
    frame = pd.DataFrame(
        {
            "day": pd.date_range("2025-01-01", periods=150),
            "price": price,
            "sales": 500 - 20 * price + rng.normal(0, 3, 150),
        }
    )
    result = plainml.forecast(frame, "sales", inputs=["price"], horizon=7, **QUIET)
    assert any("Higher price goes with lower sales" in s for s in result.insights)
