"""Models written as plain numbers, and the Go server that runs them (`plainml deploy --go`)."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import plainml
from plainml.deploy import GO_SOURCE, deploy
from plainml.portable import write_portable
from plainml.predicting import load_model, predict

GO = shutil.which("go")
needs_go = pytest.mark.skipif(GO is None, reason="Go isn't installed")


def make_data(task: str, rows: int = 400, seed: int = 0) -> pd.DataFrame:
    """Every kind of column, with blanks, currency, rare categories and dates."""
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 80, rows).astype(float)
    income = rng.normal(60_000, 15_000, rows)
    plan = rng.choice(["basic", "pro", "team"], rows)
    signup = pd.Timestamp("2021-01-01") + pd.to_timedelta(rng.integers(0, 900, rows), unit="D")
    words = ["called", "support", "billing", "happy", "slow", "the", "café", "İstanbul", "x_1"]
    score = (age - 45) / 12 + (plan == "team") * 1.2 - (income - 60_000) / 20_000
    score = score + rng.normal(0, 0.7, rows)
    data = pd.DataFrame(
        {
            "age": age,
            "income": [f"${v:,.0f}" for v in income],
            "plan": plan,
            "code": rng.choice([1, 2, 3, 7], rows),
            "city": rng.choice([f"c{i}" for i in range(40)], rows, p=[0.61, *[0.01] * 39]),
            "member": rng.random(rows) > 0.5,
            "signup": signup.strftime("%d/%m/%Y"),
            "notes": [" ".join(rng.choice(words, 6)) + f" n{i}" for i in range(rows)],
        }
    )
    data.loc[rng.random(rows) < 0.1, "age"] = None
    data.loc[rng.random(rows) < 0.1, "plan"] = None
    data["y"] = {
        "binary": np.where(score > 0.3, "yes", "no"),
        "multiclass": np.digitize(score, [-0.8, 0.8]) * 10,
        "regression": np.exp(score / 3) * 100,
    }[task]
    return data


def new_rows() -> list[dict[str, Any]]:
    """Rows the model hasn't seen, some with odd values a caller might send."""
    rows = json.loads(make_data("binary", 60, seed=1).drop(columns="y").to_json(orient="records"))
    odd: list[dict[str, Any]] = [
        {"age": "1,200"},
        {"age": "n/a", "income": "(5)"},
        {"age": "45%", "plan": "  pro "},
        {"plan": "never seen", "city": None},
        {"plan": 5, "code": 1.0},
        {"code": "01", "member": "True"},
        {"code": 2.5, "city": "zz"},
        {"signup": "31/02/2022"},
        {"signup": "5/3/2022", "notes": ""},
        {"signup": "not a date", "notes": "CALLED Called called"},
        {"notes": 12},
        {"notes": "the the !!!"},
    ]
    return [{**row, **change} for row, change in zip(rows, odd + [{}] * 48, strict=True)]


@pytest.fixture(scope="module")
def server(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("go") / "server.exe"
    assert GO is not None
    subprocess.run([GO, "build", "-o", str(path), "."], cwd=GO_SOURCE, check=True)
    return path


@contextmanager
def running(server: Path, model: Path, key: str = "") -> Iterator[str]:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{probe.getsockname()[1]}"
    # the rest of the environment too: Windows can't open a socket without SYSTEMROOT
    env = {**os.environ, "PLAINML_API_KEY": key}
    process = subprocess.Popen([str(server), "-addr", address, str(model)], env=env)
    try:
        for _ in range(100):
            assert process.poll() is None, "the server stopped"
            try:
                urllib.request.urlopen(f"http://{address}/health", timeout=5).close()
                break
            except OSError:
                time.sleep(0.05)
        yield f"http://{address}"
    finally:
        process.terminate()
        process.wait()


def ask(url: str, body: Any = None, key: str = "") -> tuple[int, Any]:
    data = body if isinstance(body, bytes) or body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data, {"X-API-Key": key})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


BOOSTERS = {"lightgbm": "lightgbm", "xgboost": "xgboost", "catboost": "catboost"}


@needs_go
@pytest.mark.parametrize(
    ("task", "models", "options"),
    [
        ("binary", ["linear"], {}),
        ("binary", ["histgb"], {}),
        ("binary", ["svm"], {}),
        ("binary", ["catboost"], {}),
        ("binary", ["xgboost"], {}),
        ("binary", ["lightgbm"], {}),
        ("binary", ["nb", "rf"], {"calibrate": True}),
        ("binary", ["linear", "tree"], {"threshold": "on"}),
        ("multiclass", ["svm"], {}),
        ("multiclass", ["linear_svm"], {}),
        ("multiclass", ["sgd"], {}),
        ("multiclass", ["mlp"], {}),
        ("multiclass", ["lda"], {}),
        ("multiclass", ["gbm"], {"calibrate": True}),
        ("multiclass", ["catboost"], {}),
        ("multiclass", ["xgboost"], {}),
        ("multiclass", ["lightgbm"], {}),
        ("regression", ["ridge", "extratrees", "histgb"], {}),
        ("regression", ["ridge"], {"log_target": True}),
        ("regression", ["svm"], {}),
        ("regression", ["gamma"], {}),
        ("regression", ["catboost"], {}),
        ("regression", ["xgboost"], {}),
        ("regression", ["lightgbm"], {}),
    ],
    ids=lambda v: "-".join(v) if isinstance(v, (list, dict)) else v,
)
def test_go_matches_python(
    task: str, models: list[str], options: dict[str, Any], server: Path, tmp_path: Path
) -> None:
    for name in models:
        if name in BOOSTERS:
            pytest.importorskip(BOOSTERS[name])
    kind = "regression" if task == "regression" else "classification"
    result = plainml.train(
        make_data(task),
        "y",
        task=kind,
        models=models,
        cv=3,
        out_dir=tmp_path / "runs",
        verbose=False,
        report=False,
        **options,
    )
    model, meta = load_model(result.run_dir)
    write_portable(model, meta, tmp_path / "m.plainml")
    rows = new_rows()
    with running(server, tmp_path / "m.plainml") as url:
        status, answer = ask(f"{url}/predict", {"rows": rows})
    assert status == 200, answer
    expected = predict(
        model, pd.DataFrame(rows, dtype=object), include_input=False, proba=kind != "regression"
    ).to_dict("records")
    for python, go in zip(expected, answer["predictions"], strict=True):
        assert list(python) == list(go)
        if kind == "classification":
            assert python.pop("predicted_y") == go.pop("predicted_y")
        assert python == pytest.approx(go, rel=1e-5, abs=1.01e-4)


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("runs")
    return plainml.train(
        make_data("binary"), "y", models=["linear"], cv=3, out_dir=out, verbose=False, report=False
    ).run_dir


@needs_go
def test_go_api(run: Path, server: Path, tmp_path: Path) -> None:
    folder = deploy(run, output=tmp_path / "image", go=True, verbose=False)
    row = new_rows()[20]
    with running(server, folder / "model.plainml", key="secret") as url:
        assert ask(f"{url}/health") == (200, {"status": "ok"})
        assert ask(f"{url}/")[0] == 401
        assert ask(f"{url}/predict", {"rows": [row]}, key="wrong")[0] == 401

        status, about = ask(f"{url}/", key="secret")
        assert status == 200 and "age" in json.dumps(about)
        _, wrapped = ask(f"{url}/predict", {"rows": [row]}, key="secret")
        for shape in ([row], row):
            assert ask(f"{url}/predict", shape, key="secret") == (200, wrapped)
        assert wrapped["missing_columns"] == []

        fewer = {k: v for k, v in row.items() if k not in ("plan", "age")}
        _, answer = ask(f"{url}/predict", fewer, key="secret")
        assert answer["missing_columns"] == ["age", "plan"]
        for bad in (b"{", b"[]", b"3", {"rows": [1]}, {"nothing": 1}, {"age": [1]}, {"age": "inf"}):
            status, answer = ask(f"{url}/predict", bad, key="secret")
            assert status == 422 and answer["detail"], bad


@needs_go
def test_go_server_refuses_a_model_that_disagrees(run: Path, server: Path, tmp_path: Path) -> None:
    import gzip

    model, meta = load_model(run)
    path = tmp_path / "m.plainml"
    write_portable(model, meta, path)
    raw = bytearray(gzip.decompress(path.read_bytes()))
    size = int.from_bytes(raw[8:16], "little")
    raw[16 + size :] = bytes(len(raw) - 16 - size)  # every coefficient becomes 0
    path.write_bytes(gzip.compress(bytes(raw)))
    checked = subprocess.run([str(server), "-check", str(path)], capture_output=True, text=True)
    assert checked.returncode != 0 and "Python gave" in checked.stderr


def test_deploy_go_folder(run: Path, tmp_path: Path) -> None:
    folder = deploy(run, output=tmp_path / "image", go=True, port=9000, verbose=False)
    dockerfile = (folder / "Dockerfile").read_text()
    assert "FROM scratch" in dockerfile and "-check" in dockerfile and ":9000" in dockerfile
    assert (folder / "server" / "main.go").is_file() and (folder / "server" / "go.mod").is_file()
    assert not (folder / "model.joblib").exists() and not (folder / "requirements.txt").exists()
    assert "/docs" not in (folder / "README.md").read_text()
    with pytest.raises(plainml.PlainMLError, match="--python"):
        deploy(run, output=tmp_path / "other", go=True, python="3.12", verbose=False)


def test_unsupported_models_say_what_to_do(tmp_path: Path) -> None:
    result = plainml.train(
        make_data("binary"),
        "y",
        models=["knn"],
        cv=3,
        out_dir=tmp_path / "runs",
        verbose=False,
        report=False,
    )
    with pytest.raises(plainml.PlainMLError) as error:
        deploy(result.run_dir, output=tmp_path / "image", go=True, verbose=False)
    assert "--go" in f"{error.value} {error.value.hint}"
    assert not (tmp_path / "image").exists()
