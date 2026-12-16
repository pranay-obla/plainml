"""Group and time splits: test rows the model can't have seen, in the test set and in every fold."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

import plainml
from plainml.cli import cli
from plainml.errors import PlainMLError
from plainml.splitting import split_by_group, split_by_time, time_values

FAST = {"models": ["tree"], "cv": 3, "verbose": False}


def _customers(n_customers: int = 40, per_customer: int = 10, seed: int = 0) -> pd.DataFrame:
    """Each customer has a fixed 'signature' and a random label: nothing generalises to new ones.

    A random split lets a tree recognise customers it has already seen; a group split can't.
    """
    rng = np.random.default_rng(seed)
    signature = rng.normal(size=n_customers)
    label = rng.choice(["no", "yes"], n_customers)
    ids = np.repeat(np.arange(n_customers), per_customer)
    return pd.DataFrame(
        {
            "customer_id": [f"C{i:03d}" for i in ids],
            "signature": signature[ids],
            "noise": rng.normal(size=len(ids)),
            "churned": label[ids],
        }
    )


@pytest.fixture
def customers_csv(tmp_path: Path) -> Path:
    path = tmp_path / "visits.csv"
    _customers().to_csv(path, index=False)
    return path


@pytest.fixture
def sales_csv(tmp_path: Path) -> Path:
    rng = np.random.default_rng(1)
    n = 200
    dates = pd.date_range("2025-01-01", periods=n, freq="D")
    frame = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "price": rng.uniform(5, 15, n),
            "promo": rng.integers(0, 2, n),
        }
    )
    frame["revenue"] = 100 + 3 * np.arange(n) - 4 * frame["price"] + 20 * frame["promo"]
    frame = frame.sample(frac=1, random_state=0)  # time order shouldn't depend on file order
    path = tmp_path / "sales.csv"
    frame.to_csv(path, index=False)
    return path


# --- the splits themselves ----------------------------------------------------------------


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_group_split_keeps_groups_apart(task: str) -> None:
    frame = _customers()
    X = frame[["signature", "noise"]]
    y = frame["churned"] if task == "classification" else frame["signature"] * 2
    groups = frame["customer_id"]
    split = split_by_group(X, y, task, groups, "customer_id", cv=5, test_size=0.2, seed=0)

    train_groups = set(groups.loc[split.X_train.index])
    test_groups = set(groups.loc[split.X_test.index])
    assert train_groups and test_groups and not train_groups & test_groups
    assert len(split.X_train) + len(split.X_test) == len(frame)
    assert split.method == "group" and split.by == "customer_id" and split.folds == 5
    train_ids = groups.loc[split.X_train.index].to_numpy()
    for fit, check in split.cv:
        assert not set(train_ids[fit]) & set(train_ids[check])
    assert "customer_id" in split.description


def test_group_split_needs_enough_groups() -> None:
    frame = _customers(n_customers=3)
    with pytest.raises(PlainMLError, match="only 3 different values"):
        split_by_group(
            frame[["signature"]],
            frame["churned"],
            "regression",
            frame["customer_id"],
            "customer_id",
            cv=5,
            test_size=0.2,
            seed=0,
        )


def test_group_split_uses_fewer_folds_for_few_groups() -> None:
    frame = _customers(n_customers=5)
    split = split_by_group(
        frame[["signature"]],
        frame["signature"],
        "regression",
        frame["customer_id"],
        "customer_id",
        cv=5,
        test_size=0.2,
        seed=0,
    )
    assert split.folds == 4  # one customer is held out for the test; four are left
    assert any("fold" in note for note in split.notes)


def test_time_split_tests_on_the_latest_rows() -> None:
    n = 100
    rng = np.random.default_rng(0)
    times = pd.Series(pd.date_range("2024-01-01", periods=n, freq="D")[rng.permutation(n)])
    X = pd.DataFrame({"x": rng.normal(size=n)})
    y = pd.Series(rng.normal(size=n))
    split = split_by_time(X, y, "regression", times, "date", cv=4, test_size=0.2)

    assert times.loc[split.X_train.index].max() < times.loc[split.X_test.index].min()
    assert len(split.X_test) == 20
    ordered = times.loc[split.X_train.index].to_numpy()
    assert (np.diff(ordered) >= np.timedelta64(0, "ns")).all()  # training rows are in time order
    for fit, check in split.cv:
        assert ordered[fit].max() < ordered[check].min()
    assert "2024-03-21" in split.description  # the first test day (day 81 of 100)


def test_time_split_keeps_tied_times_together() -> None:
    times = pd.Series([2020.0] * 10 + [2021.0] * 10 + [2022.0] * 10)
    X = pd.DataFrame({"x": range(30)})
    split = split_by_time(X, pd.Series(range(30)), "regression", times, "year", 3, 0.25)
    # 25% would be 8 rows, but all 10 rows from 2022 go to the test
    assert len(split.X_test) == 10 and set(times.loc[split.X_test.index]) == {2022.0}


def test_time_split_folds_hold_every_class() -> None:
    """When a class only shows up later, validation starts once it has."""
    n = 120
    labels = ["a"] * 40 + ["a", "b"] * 40
    X = pd.DataFrame({"x": range(n)})
    split = split_by_time(X, pd.Series(labels), "classification", pd.Series(range(n)), "t", 5, 0.2)
    y_train = np.asarray(split.y_train)
    assert split.folds == 5
    for fit, check in split.cv:
        assert set(y_train[fit]) == {"a", "b"} and fit.max() < check.min()
    assert any("once every class has shown up" in note for note in split.notes)


def test_time_split_with_one_early_class_fails_clearly() -> None:
    labels = ["a"] * 95 + ["b"] * 5
    X = pd.DataFrame({"x": range(100)})
    with pytest.raises(PlainMLError, match="hold only one class"):
        split_by_time(X, pd.Series(labels), "classification", pd.Series(range(100)), "t", 5, 0.05)


def test_time_values() -> None:
    assert time_values(pd.Series([2001, 2002]), "year").tolist() == [2001.0, 2002.0]
    dates = time_values(pd.Series(["03/01/2024", "15/01/2024"]), "d")
    assert dates.iloc[1] == pd.Timestamp("2024-01-15")  # day first
    assert time_values(pd.Series(["1,200", "1,300"]), "n").tolist() == [1200.0, 1300.0]
    with pytest.raises(PlainMLError, match="doesn't hold dates or numbers"):
        time_values(pd.Series(["red", "green", "blue"]), "colour")


# --- training with them ---------------------------------------------------------------------


def test_group_split_gives_honest_scores(customers_csv: Path) -> None:
    """The point of --group: a random split rewards recognising customers, a group split doesn't."""
    random = plainml.train(customers_csv, target="churned", **FAST)
    grouped = plainml.train(customers_csv, target="churned", group="customer_id", **FAST)
    assert random.cv_score > 0.8 and random.holdout_scores["f1"] > 0.9
    assert grouped.cv_score < 0.7 and grouped.holdout_scores["f1"] < 0.7

    info = json.loads((grouped.run_dir / "run.json").read_text())
    assert info["split"]["method"] == "group" and info["split"]["by"] == "customer_id"
    assert info["options"]["group"] == "customer_id"
    assert info["schema"]["dropped"]["customer_id"] == "used to keep rows together (--group)"
    assert "customer_id" in info["split"]["description"]
    assert "kept together by customer_id" in grouped.report_path.read_text(encoding="utf-8")
    assert "which no model saw" in (grouped.run_dir / "model_card.md").read_text(encoding="utf-8")
    # the default split is described too, and older runs keep their 'stratified' flag
    random_info = json.loads((random.run_dir / "run.json").read_text())
    assert random_info["split"]["method"] == "stratified" and random_info["split"]["stratified"]


def test_group_column_kept_as_input_with_keep(customers_csv: Path) -> None:
    result = plainml.train(
        customers_csv, target="churned", group="customer_id", keep=["customer_id"], **FAST
    )
    assert "customer_id" in result.model.plainml_meta_["features"]


def test_time_split_training(sales_csv: Path) -> None:
    result = plainml.train(
        sales_csv, target="revenue", time="date", models=["linear"], cv=3, verbose=False
    )
    info = json.loads((result.run_dir / "run.json").read_text())
    assert info["split"]["method"] == "time" and info["split"]["by"] == "date"
    holdout = pd.read_csv(result.run_dir / "holdout_predictions.csv")
    assert pd.to_datetime(holdout["date"]).min() == pd.Timestamp(
        "2025-06-10"
    )  # the last 40 of 200 days
    assert result.holdout_scores["r2"] > 0.9
    assert "date" in result.model.plainml_meta_["features"]  # still an input


def test_time_split_leaves_out_rows_without_a_time(tmp_path: Path, sales_csv: Path) -> None:
    frame = pd.read_csv(sales_csv)
    frame.loc[frame.index[:5], "date"] = None
    path = tmp_path / "gaps.csv"
    frame.to_csv(path, index=False)
    result = plainml.train(
        path, target="revenue", time="date", models=["linear"], cv=3, verbose=False
    )
    info = json.loads((result.run_dir / "run.json").read_text())
    assert info["data"]["rows"] == len(frame) - 5
    assert any("Left out 5 rows with no 'date'" in note for note in info["notes"])


def test_tune_keeps_the_group_split(customers_csv: Path) -> None:
    first = plainml.train(customers_csv, target="churned", group="customer_id", **FAST)
    tuned = plainml.tune(first.run_dir, trials=2, verbose=False)
    info = plainml.load_run(tuned.run_dir).info
    assert info["split"]["method"] == "group"
    assert tuned.cv_score < 0.75


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"group": "customer_id", "time": "noise"}, "not both"),
        ({"group": "churned"}, "is the column to predict"),
        ({"time": "nope"}, "Time column"),
    ],
)
def test_split_option_errors(customers_csv: Path, options: dict[str, str], message: str) -> None:
    with pytest.raises(PlainMLError, match=message):
        plainml.train(customers_csv, target="churned", **options, **FAST)


# --- hints and the command line -------------------------------------------------------------


def test_profile_suggests_group_and_time(tmp_path: Path) -> None:
    frame = _customers()
    frame["visit_date"] = pd.date_range("2025-01-01", periods=len(frame), freq="h").strftime(
        "%Y-%m-%d %H:%M"
    )
    path = tmp_path / "visits.csv"
    frame.to_csv(path, index=False)

    plain = plainml.train(path, target="churned", **FAST)
    codes = {issue.code: issue for issue in plain.profile.issues}
    assert "--group customer_id" in (codes["repeats"].hint or "")
    assert "--time visit_date" in (codes["time"].hint or "")

    grouped = plainml.train(path, target="churned", group="customer_id", **FAST)
    assert not {"repeats", "time"} & {issue.code for issue in grouped.profile.issues}


def test_cli_and_config(customers_csv: Path, tmp_path: Path) -> None:
    result = CliRunner().invoke(
        cli,
        [
            "train",
            str(customers_csv),
            "-t",
            "churned",
            "--group",
            "customer_id",
            "--models",
            "tree",
            "--cv",
            "3",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "which no model saw while training" in " ".join(result.output.split())

    config = tmp_path / "plainml.yaml"
    config.write_text(
        f"data: {customers_csv.as_posix()}\ntarget: churned\ngroup: customer_id\nmodels: [tree]\ncv: 3\n"
    )
    trained = plainml.train(config=config, verbose=False)
    assert plainml.load_run(trained.run_dir).info["split"]["method"] == "group"
    assert "group: customer_id" in (trained.run_dir / "config.yaml").read_text()
