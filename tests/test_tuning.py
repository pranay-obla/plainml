"""Tuning: which models it picks, starting from a run, and what it refuses."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

import plainml
from plainml import tuning
from plainml.errors import PlainMLError

QUICK: dict[str, Any] = {"trials": 2, "cv": 3, "verbose": False}


@pytest.fixture()
def tree_run(iris_csv: Path, tmp_path: Path) -> Path:
    """A run on a copy of the data, so a test can change the file."""
    data = tmp_path / "flowers.csv"
    data.write_text(iris_csv.read_text())
    return plainml.train(
        data, target="species", models=["tree", "nb", "knn"], cv=3, verbose=False, report=False
    ).run_dir


def test_tuning_a_run_uses_its_best_models(tree_run: Path) -> None:
    result = plainml.tune(tree_run, top=1, **QUICK)
    info = plainml.load_run(result.run_dir).info
    assert info["kind"] == "tune" and info["target"] == "species"
    assert len(info["tuning"]["models"]) == 1
    board = result.leaderboard.set_index("key")
    assert "baseline" in board.index and sum("@default" in key for key in board.index) == 1


def test_changed_data_is_pointed_out(tree_run: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = Path(plainml.load_run(tree_run).info["data"]["source"])
    source.write_text("\n".join(source.read_text().splitlines()[:-10]) + "\n")
    plainml.tune(tree_run, models=["tree"], trials=1, cv=3)
    assert "data has changed since that run" in " ".join(capsys.readouterr().out.split())


def test_what_cant_be_tuned_is_explained(
    tree_run: Path, iris_csv: Path, customers_csv: Path
) -> None:
    with pytest.raises(PlainMLError, match="needs --target"):
        plainml.tune(iris_csv, **QUICK)
    with pytest.raises(PlainMLError, match="at least 1"):
        plainml.tune(tree_run, trials=0)
    groups = plainml.cluster(customers_csv, k="2", algorithms=["kmeans"], verbose=False)
    with pytest.raises(PlainMLError, match="works on training runs"):
        plainml.tune(groups.run_dir, **QUICK)
    memory = plainml.train(
        pd.read_csv(iris_csv), target="species", models=["nb"], cv=3, verbose=False, report=False
    )
    with pytest.raises(PlainMLError, match="in-memory DataFrame"):
        plainml.tune(memory.run_dir, **QUICK)


def test_a_model_for_another_task_is_skipped(
    diabetes_csv: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    result = plainml.tune(diabetes_csv, "target", models=["nb", "tree"], trials=1, cv=3)
    assert "Skipping nb" in capsys.readouterr().out and "tree" in set(result.leaderboard["key"])
    with pytest.raises(PlainMLError, match="No tunable models"):
        plainml.tune(diabetes_csv, "target", models=["nb"], **QUICK)


def test_a_search_that_fails_leaves_the_others(
    iris_csv: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    name = "_search_optuna" if tuning.is_installed("optuna") else "_search_random"
    real = getattr(tuning, name)

    def search(ctx: Any, base: Any, space: Any, *args: Any) -> Any:
        if "n_neighbors" in space:
            raise RuntimeError("no luck")
        return real(ctx, base, space, *args)

    monkeypatch.setattr(tuning, name, search)
    result = plainml.tune(iris_csv, "species", models=["knn", "tree"], trials=2, cv=3)
    assert "failed: no luck" in capsys.readouterr().out
    assert {"tree", "knn@default"} <= set(result.leaderboard["key"])


@pytest.mark.parametrize(
    "spec",
    [
        ("int", 2, 50, True),
        ("int", 1, 9, False),
        ("float", 0.01, 10.0, True),
        ("float", 0.5, 1.0, False),
    ],
)
def test_random_search_stays_inside_the_limits(spec: tuple[Any, ...]) -> None:
    choices = tuning._distribution(spec)
    values = choices if isinstance(choices, list) else choices.rvs(200, random_state=0)
    assert min(values) >= spec[1] and max(values) <= spec[2]
