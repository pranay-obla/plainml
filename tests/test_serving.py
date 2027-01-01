"""The prediction API: forecasts, bad requests, and the notes printed when it starts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import plainml

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

try:
    from fastapi.testclient import TestClient
except RuntimeError as exc:  # Starlette 1.10+ wants httpx2 for its test client
    pytest.skip(str(exc), allow_module_level=True)

from plainml import serve


@pytest.fixture(scope="module")
def shops(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    """A forecast model with one series per shop, served."""
    days = pd.date_range("2025-01-01", periods=90, freq="D")
    wave = np.tile([1.0, 1.1, 1.2, 1.0, 0.9, 1.4, 1.3], 13)[:90]
    frame = pd.concat(
        pd.DataFrame({"day": days, "shop": shop, "sales": level * wave})
        for shop, level in (("north", 100), ("south", 40))
    )
    result = plainml.forecast(
        frame,
        "sales",
        group="shop",
        horizon=6,
        models=["ridge"],
        out_dir=tmp_path_factory.mktemp("runs"),
        report=False,
        verbose=False,
    )
    return TestClient(serve.create_app(result.run_dir))


@pytest.fixture(scope="module")
def iris_model(tmp_path_factory: pytest.TempPathFactory, iris_csv: Path) -> Path:
    return plainml.train(
        iris_csv,
        target="species",
        models=["nb"],
        ensemble=False,
        cv=3,
        out_dir=tmp_path_factory.mktemp("runs"),
        report=False,
        verbose=False,
    ).run_dir


def test_forecast_endpoint(shops: TestClient) -> None:
    rows = shops.post("/forecast").json()["forecast"]  # no body: the model's own horizon
    assert len(rows) == 12 and {row["shop"] for row in rows} == {"north", "south"}
    assert rows[0]["date"].startswith("2025-04-01")
    assert rows[0]["lower_80"] <= rows[0]["forecast"] <= rows[0]["upper_80"]
    assert len(shops.post("/forecast", json={"horizon": 2}).json()["forecast"]) == 4


def test_forecast_endpoint_picks_series(shops: TestClient) -> None:
    for wanted in ("south", ["south"]):
        rows = shops.post("/forecast", json={"horizon": 3, "groups": wanted}).json()["forecast"]
        assert len(rows) == 3 and {row["shop"] for row in rows} == {"south"}
    unknown = shops.post("/forecast", json={"groups": ["north", "west"]})
    assert unknown.status_code == 422 and unknown.json()["detail"] == "Unknown shop: west"


@pytest.mark.parametrize("horizon", [-1, 10_001, "soon", [3], {"days": 3}])
def test_forecast_endpoint_explains_a_bad_horizon(shops: TestClient, horizon: Any) -> None:
    client = TestClient(shops.app, raise_server_exceptions=False)
    answer = client.post("/forecast", json={"horizon": horizon})
    assert answer.status_code == 422 and "horizon" in answer.json()["detail"]


def test_forecast_endpoint_explains_bad_groups(shops: TestClient) -> None:
    client = TestClient(shops.app, raise_server_exceptions=False)
    assert client.post("/forecast", json={"groups": 7}).status_code == 422


def test_forecast_models_have_no_predict_endpoint(shops: TestClient) -> None:
    assert shops.post("/predict", json={"rows": [{"day": "2025-01-01"}]}).status_code == 404


def test_predict_accepts_three_shapes_and_blanks(iris_model: Path) -> None:
    client = TestClient(serve.create_app(iris_model))
    row = client.get("/").json()["example_request"]["rows"][0]
    for body in ({"rows": [row]}, [row], row):
        answer = client.post("/predict", json=body).json()
        assert len(answer["predictions"]) == 1 and answer["missing_columns"] == []
    left_out = sorted(row)[0]
    partial = {k: v for k, v in row.items() if k != left_out}
    answer = client.post("/predict", json=[partial, {**row, left_out: None}]).json()
    assert answer["missing_columns"] == [] and len(answer["predictions"]) == 2
    answer = client.post("/predict", json=partial).json()
    assert answer["missing_columns"] == [left_out] and answer["predictions"][0]["confidence"] > 0


@pytest.mark.parametrize("body", [[], {"rows": []}, {"rows": "all"}, [1, 2], "rows", 7])
def test_predict_rejects_other_shapes(iris_model: Path, body: Any) -> None:
    answer = TestClient(serve.create_app(iris_model)).post("/predict", json=body)
    assert answer.status_code == 422 and "rows" in str(answer.json()["detail"])


def test_the_api_key_can_come_from_the_environment(
    iris_model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(serve.API_KEY_ENV, "s3cret")
    client = TestClient(serve.create_app(iris_model))
    assert client.get("/").status_code == 401 and client.get("/health").status_code == 200
    assert client.get("/", headers={serve.API_KEY_HEADER: "s3cret"}).status_code == 200


def test_values_are_json_safe() -> None:
    frame = pd.DataFrame(
        {
            "a": [np.float64(1.5), np.nan],
            "b": [pd.Timestamp("2025-01-02"), pd.Timestamp("2025-01-03")],
        }
    )
    assert serve._records(frame) == [
        {"a": 1.5, "b": "2025-01-02T00:00:00"},
        {"a": None, "b": "2025-01-03T00:00:00"},
    ]


def test_serve_says_who_can_reach_it(
    iris_model: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import uvicorn

    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: calls.append(options))
    monkeypatch.delenv(serve.API_KEY_ENV, raising=False)
    serve.serve(iris_model, port=9001)
    output = capsys.readouterr().out
    assert calls[0]["host"] == "127.0.0.1" and calls[0]["port"] == 9001
    assert "http://localhost:9001" in output and "all network interfaces" not in output
    serve.serve(iris_model, host="0.0.0.0")
    assert "all network interfaces" in capsys.readouterr().out
    serve.serve(iris_model, host="0.0.0.0", api_key="s3cret")
    output = capsys.readouterr().out
    assert serve.API_KEY_HEADER in output and "s3cret" not in output
    assert "all network interfaces" not in output
