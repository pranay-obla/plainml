"""Reading and writing files, predicting files in pieces, and loading models from elsewhere."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest

import plainml
from plainml import io, predicting
from plainml.errors import PlainMLError
from plainml.io import load_data, save_table
from plainml.runs import create_run_dir, list_runs, resolve_model_path, resolve_run, runs_to_prune

FAST: dict[str, Any] = {
    "models": ["nb"],
    "ensemble": False,
    "cv": 3,
    "verbose": False,
    "report": False,
}


@pytest.fixture(scope="module")
def iris_run(tmp_path_factory: pytest.TempPathFactory, iris_csv: Path) -> Path:
    out = tmp_path_factory.mktemp("runs")
    return plainml.train(iris_csv, target="species", out_dir=out, **FAST).run_dir


# --- reading ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name", ["d.csv", "d.tsv", "d.xlsx", "d.json", "d.jsonl", "d.parquet", "d.feather"]
)
def test_every_format_keeps_the_values(tmp_path: Path, name: str) -> None:
    if name.endswith((".parquet", ".feather")):
        pytest.importorskip("pyarrow")
    frame = pd.DataFrame({"n": [1.5, None, 3.0], "word": ["é", "b, c", 'say "hi"']})
    path = tmp_path / name
    if name.endswith(".feather"):
        frame.to_feather(path)
    else:
        save_table(frame, path)
    loaded = load_data(path)
    assert loaded["word"].tolist() == frame["word"].tolist()
    assert loaded["n"].isna().tolist() == [False, True, False] and loaded["n"][2] == 3


def test_compressed_and_piped_files(tmp_path: Path) -> None:
    frame = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    frame.to_csv(tmp_path / "d.csv.gz", index=False)
    frame.to_csv(tmp_path / "d.txt", index=False, sep="|")
    for name in ("d.csv.gz", "d.txt"):
        pd.testing.assert_frame_equal(load_data(tmp_path / name), frame, check_dtype=False)


def test_choosing_a_sheet(tmp_path: Path) -> None:
    path = tmp_path / "book.xlsx"
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"a": [1]}).to_excel(writer, sheet_name="Orders", index=False)
        pd.DataFrame({"b": [1, 2]}).to_excel(writer, sheet_name="Refunds", index=False)
    assert list(load_data(path, sheet="Orders").columns) == ["a"]
    assert list(load_data(path, sheet=1).columns) == ["b"]
    with pytest.raises(PlainMLError, match="Did you mean 'Orders'") as caught:
        load_data(path, sheet="Order")
    assert "Refunds" in (caught.value.hint or "")


def test_polars_reads_the_same_table(tmp_path: Path) -> None:
    pytest.importorskip("polars")
    pytest.importorskip("pyarrow")
    (tmp_path / "comma.csv").write_text("a,b\n1,x\n2,y\n")
    (tmp_path / "semi.csv").write_text("a;b\n1;x\n2;y\n")  # common in Europe
    for name in ("comma.csv", "semi.csv"):
        with_polars = load_data(tmp_path / name, engine="polars")
        assert list(with_polars.columns) == ["a", "b"] and len(with_polars) == 2, name
    (tmp_path / "old.csv").write_bytes("a,b\n1,Curaçao\n".encode("cp1252"))
    assert load_data(tmp_path / "old.csv", engine="polars")["b"].tolist() == ["Curaçao"]


def test_what_cant_be_read_is_explained(tmp_path: Path) -> None:
    with pytest.raises(PlainMLError, match="is a folder"):
        load_data(tmp_path)
    (tmp_path / "headers.csv").write_text("a,b\n")
    with pytest.raises(PlainMLError, match="empty"):
        load_data(tmp_path / "headers.csv")
    with pytest.raises(PlainMLError, match="duplicate column names: a"):
        load_data(pd.DataFrame([[1, 2]], columns=["a", "a"]))
    with pytest.raises(PlainMLError, match="does not exist") as caught:
        load_data(tmp_path / "zzz.csv")
    assert "headers.csv" in (caught.value.hint or "")  # says what is there instead


def test_passwords_are_never_shown() -> None:
    shown = io.describe_source("postgresql://ann:s3cret@db.example/shop")
    assert shown == "postgresql://db.example/shop"
    assert io.source_stem("postgresql://ann:s3cret@db.example/shop") == "database"


# --- predicting in pieces -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "output"),
    [("in.tsv", "out.tsv"), ("in.csv", "out.parquet"), ("in.parquet", "out.csv")],
)
def test_chunks_match_predicting_all_at_once(
    iris_run: Path, iris_csv: Path, tmp_path: Path, source: str, output: str
) -> None:
    if ".parquet" in source + output:
        pytest.importorskip("pyarrow")
    frame = pd.read_csv(iris_csv)
    save_table(frame, tmp_path / source)
    whole = plainml.predict(iris_run, frame)
    plainml.predict(iris_run, tmp_path / source, output=tmp_path / output, chunk_size=40)
    streamed = load_data(tmp_path / output)
    assert streamed["predicted_species"].tolist() == whole["predicted_species"].tolist()
    assert np.allclose(streamed["confidence"], whole["confidence"])


def test_chunks_in_an_older_encoding(iris_run: Path, iris_csv: Path, tmp_path: Path) -> None:
    frame = pd.read_csv(iris_csv).assign(place="Curaçao")
    frame.to_csv(tmp_path / "old.csv", index=False, encoding="cp1252")
    plainml.predict(iris_run, tmp_path / "old.csv", output=tmp_path / "out.csv", chunk_size=60)
    assert set(pd.read_csv(tmp_path / "out.csv")["place"]) == {"Curaçao"}


def test_chunks_say_what_they_need(iris_run: Path, iris_csv: Path, tmp_path: Path) -> None:
    save_table(pd.read_csv(iris_csv), tmp_path / "d.xlsx")
    with pytest.raises(PlainMLError, match="local CSV, TSV or Parquet"):
        plainml.predict(iris_run, tmp_path / "d.xlsx", output=tmp_path / "o.csv", chunk_size=10)
    with pytest.raises(PlainMLError, match=r"saved as \.csv"):
        plainml.predict(iris_run, iris_csv, output=tmp_path / "o.json", chunk_size=10)
    (tmp_path / "none.csv").write_text(iris_csv.read_text().splitlines()[0] + "\n")
    with pytest.raises(PlainMLError, match="has no rows"):
        plainml.predict(iris_run, tmp_path / "none.csv", output=tmp_path / "o.csv", chunk_size=10)


# --- models from elsewhere ------------------------------------------------------------------------------


def test_a_plain_scikit_learn_model_can_predict(iris_csv: Path, tmp_path: Path) -> None:
    from sklearn.linear_model import LinearRegression
    from sklearn.tree import DecisionTreeClassifier

    frame = pd.read_csv(iris_csv)
    X, y = frame.drop(columns="species"), frame["species"]
    joblib.dump(DecisionTreeClassifier(random_state=0).fit(X, y), tmp_path / "tree.joblib")
    predicted = plainml.predict(tmp_path / "tree.joblib", frame.assign(id=1))  # extras are fine
    assert (predicted["predicted_target"] == y).all()
    line = LinearRegression().fit(X.iloc[:, :3], X.iloc[:, 3])
    assert "confidence" not in plainml.predict(line, X).columns
    unnamed = DecisionTreeClassifier().fit(X.to_numpy(), y)
    with pytest.raises(PlainMLError, match="doesn't record its input columns"):
        plainml.predict(unnamed, X)


def test_damaged_model_files_are_explained(
    iris_run: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    broken = tmp_path / "broken.joblib"
    broken.write_bytes(b"not a model")
    with pytest.raises(PlainMLError, match="Couldn't load the model"):
        predicting.load_model(broken)

    def missing(path: Any) -> Any:
        raise ModuleNotFoundError("No module named 'xgboost'", name="xgboost")

    monkeypatch.setattr(predicting.joblib, "load", missing)
    with pytest.raises(PlainMLError, match="needs the package 'xgboost'") as caught:
        predicting.load_model(iris_run)
    assert "pip install" in (caught.value.hint or "")


def test_a_model_from_another_plainml_says_so(
    iris_run: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = joblib.load(iris_run / "model.joblib")
    model.plainml_meta_["plainml_version"] = "0.1.0"
    joblib.dump(model, tmp_path / "old.joblib")
    predicting.load_model(tmp_path / "old.joblib")
    assert "made with plainml 0.1.0" in " ".join(capsys.readouterr().out.split())


# --- scoring on new data -----------------------------------------------------------------------------------


def test_evaluate_warns_when_the_data_changed(
    iris_run: Path, iris_csv: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    frame = pd.read_csv(iris_csv)
    plainml.evaluate(iris_run, frame)
    assert "in line with training time" in capsys.readouterr().out
    shuffled = frame.assign(species=frame["species"].sample(frac=1, random_state=0).to_numpy())
    result = plainml.evaluate(iris_run, shuffled)
    assert "noticeably worse than at training time" in " ".join(capsys.readouterr().out.split())
    assert result["scores"]["accuracy"] < 0.6
    with pytest.raises(PlainMLError, match="needs the target column"):
        plainml.evaluate(iris_run, frame.drop(columns="species"))
    with pytest.raises(PlainMLError, match="Pass labelled data"):
        plainml.evaluate(iris_run)


def test_evaluate_numbers_and_several_targets(diabetes_csv: Path, multilabel_csv: Path) -> None:
    numbers = plainml.train(diabetes_csv, target="target", **{**FAST, "models": ["linear"]})
    scores = plainml.evaluate(numbers.run_dir, diabetes_csv, verbose=False)["scores"]
    assert scores["r2"] > 0.4
    labels = plainml.train(
        multilabel_csv, target=["is_spam", "is_urgent"], **{**FAST, "models": ["tree"]}
    )
    result = plainml.evaluate(labels.run_dir, multilabel_csv, verbose=False)
    assert set(result["scores"]) >= set(result["training_scores"])


def test_evaluate_is_for_models_with_an_answer(customers_csv: Path) -> None:
    groups = plainml.cluster(customers_csv, k="3", algorithms=["kmeans"], verbose=False)
    with pytest.raises(PlainMLError, match="supervised models"):
        plainml.evaluate(groups.run_dir, customers_csv)


# --- finding and pruning runs ---------------------------------------------------------------------------------


def _fake_run(out: Path, name: str, days_old: float = 0, kind: str = "train") -> Path:
    folder = out / name
    folder.mkdir(parents=True)
    created = (datetime.now() - timedelta(days=days_old)).isoformat(timespec="seconds")
    (folder / "run.json").write_text(json.dumps({"kind": kind, "created": created}))
    return folder


def test_finding_a_run(tmp_path: Path) -> None:
    out = tmp_path / "runs"
    first = _fake_run(out, "20250101-000000_churn")
    second = _fake_run(out, "20250102-000000_churn")
    other = _fake_run(out, "20250103-000000_churn-tuned")
    assert resolve_run("latest", out) == other
    assert resolve_run("churn", out) == second  # the newest with exactly that name
    assert resolve_run("20250101", out) == first and resolve_run(first) == first
    with pytest.raises(PlainMLError, match="matches 3 runs"):
        resolve_run("2025", out)
    with pytest.raises(PlainMLError, match="isn't a plainml run folder"):
        resolve_run(tmp_path)
    (tmp_path / "notes.txt").write_text("hi")
    with pytest.raises(PlainMLError, match="not a plainml run folder"):
        resolve_run(tmp_path / "notes.txt")
    with pytest.raises(PlainMLError, match="doesn't look like a model file"):
        resolve_model_path(tmp_path / "notes.txt")
    with pytest.raises(PlainMLError, match=r"has no model\.joblib"):
        resolve_model_path(first)


def test_pruning_spares_what_it_should(tmp_path: Path) -> None:
    out = tmp_path / "runs"
    old = _fake_run(out, "20250101-000000_a", days_old=90)
    drift = _fake_run(out, "20250102-000000_b", days_old=80, kind="drift")
    recent = _fake_run(out, "20250103-000000_c", days_old=2)
    newest = _fake_run(out, "20250104-000000_d")
    month = 30 * 86_400
    assert runs_to_prune(out, keep=1) == [old, drift, recent]
    assert runs_to_prune(out, older_than=month) == [old, drift]
    assert runs_to_prune(out, older_than=month, kind="drift") == [drift]
    assert runs_to_prune(out, keep=3, older_than=month) == [old]  # only if it fails both tests
    assert runs_to_prune(out, keep=10) == [] and newest.is_dir()
    with pytest.raises(PlainMLError, match="Say what to prune"):
        runs_to_prune(out)


def test_one_damaged_run_doesnt_hide_the_others(tmp_path: Path) -> None:
    out = tmp_path / "runs"
    good = _fake_run(out, "20250101-000000_good")
    damaged = _fake_run(out, "20250102-000000_damaged")
    (damaged / "run.json").write_text("{half a file")
    assert list_runs(out)["run"].tolist() == [good.name]


def test_runs_in_the_same_second_get_their_own_folders(tmp_path: Path) -> None:
    folders = [create_run_dir(tmp_path, "My data!/../x") for _ in range(3)]
    assert len(set(folders)) == 3 and all(f.parent == tmp_path for f in folders)
