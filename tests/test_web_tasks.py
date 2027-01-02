"""Every kind of job the website offers, its results page, and what happens when things go wrong."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("multipart")

try:
    from fastapi.testclient import TestClient
except RuntimeError as exc:  # Starlette 1.10+ wants httpx2 for its test client
    pytest.skip(str(exc), allow_module_level=True)

from plainml.errors import PlainMLError
from plainml.web import jobs, server
from plainml.web.server import create_app

LOCAL = "http://localhost:8765"


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    return TestClient(create_app(tmp_path_factory.mktemp("web") / "runs"), base_url=LOCAL)


def _upload(client: TestClient, path: Path) -> str:
    with path.open("rb") as handle:
        response = client.post("/api/uploads", files={"file": (path.name, handle, "text/csv")})
    assert response.status_code == 200, response.text
    return response.json()["id"]


def _run(client: TestClient, task: str, upload: str | None, **options: Any) -> dict[str, Any]:
    """Start a job, wait for it, and return it finished."""
    response = client.post("/api/jobs", json={"task": task, "upload": upload, "options": options})
    assert response.status_code == 200, response.text
    job = response.json()
    deadline = time.time() + 120
    while job["status"] in ("queued", "running"):
        assert time.time() < deadline, f"job still {job['status']}: {job['stage']}"
        time.sleep(0.05)
        job = client.get(f"/api/jobs/{job['id']}").json()
    return job


def _page(client: TestClient, job: dict[str, Any]) -> dict[str, Any]:
    """The results page's data for a finished job."""
    assert job["status"] == "done", job["error"]
    return client.get(f"/api/runs/{job['result']['run']}").json()


def _tiles(page: dict[str, Any]) -> dict[str, Any]:
    return {tile["label"]: tile["value"] for tile in page["tiles"]}


# --- each task -------------------------------------------------------------------------------


def test_cluster_job(client: TestClient, customers_csv: Path) -> None:
    upload = _upload(client, customers_csv)
    job = _run(client, "cluster", upload, k="3")
    page = _page(client, job)
    assert page["title"] == "Groups in the data" and page["predictable"]
    assert _tiles(page)["Groups found"] == "3" and _tiles(page)["Rows"] == "270"
    visual = page["visual"]
    assert visual["type"] == "points" and len(visual["groups"]) == 3
    assert len(visual["x"]) == len(visual["y"]) == len(visual["z"]) == len(visual["group"])

    # new rows can be put into those groups
    predicted = _run(client, "predict", upload, model=job["result"]["run"])
    assert predicted["status"] == "done", predicted["error"]
    assert "cluster" in predicted["result"]["preview"]["columns"]


def test_anomaly_job(client: TestClient, transactions_csv: Path) -> None:
    upload = _upload(client, transactions_csv)
    page = _page(client, _run(client, "anomaly", upload, contamination="2", drop="is_fraud"))
    assert page["title"] == "Unusual rows"
    assert _tiles(page)["Unusual rows"] == "16"  # 2% of 800: the form takes a percentage
    visual = page["visual"]
    assert visual["groups"] == ["Typical rows", "Unusual rows"] and sum(visual["group"]) == 16
    assert all(text.startswith("Anomaly score") for text in visual["hover"])


def test_forecast_job_and_forecasting_again(client: TestClient, sales_csv: Path) -> None:
    upload = _upload(client, sales_csv)
    job = _run(client, "forecast", upload, target="revenue", date="day", horizon="5")
    page = _page(client, job)
    assert page["title"] == "Forecasting revenue"
    assert _tiles(page)["Looks ahead"] == "5 days"
    lanes = page["visual"]["lanes"]
    assert len(lanes) == 1 and len(lanes[0]["forecast"]["y"]) == 5
    low, mid, high = (lanes[0]["forecast"][k] for k in ("lower", "y", "upper"))
    assert all(a <= b <= c for a, b, c in zip(low, mid, high, strict=True))

    # a forecast model needs no new rows, and its file is called what it is
    again = _run(client, "predict", None, model=job["result"]["run"], horizon=3)
    assert again["status"] == "done", again["error"]
    assert again["result"]["tiles"][0] == {"label": "Rows forecast", "value": "3", "sub": None}
    assert [f["name"] for f in again["result"]["files"]] == ["forecast.csv"]


def test_grouped_forecast_job(client: TestClient, tmp_path: Path) -> None:
    days = pd.date_range("2025-01-01", periods=90, freq="D").strftime("%Y-%m-%d")
    wave = np.tile([1.0, 1.1, 1.2, 1.0, 0.9, 1.4, 1.3], 13)[:90]
    path = tmp_path / "shops.csv"
    pd.concat(
        pd.DataFrame({"day": days, "shop": shop, "sales": level * wave})
        for shop, level in (("north", 100), ("south", 40))
    ).to_csv(path, index=False)
    job = _run(client, "forecast", _upload(client, path), target="sales", group="shop", horizon=4)
    page = _page(client, job)
    assert _tiles(page)["Forecasts"] == "2"
    assert {lane["name"] for lane in page["visual"]["lanes"]} == {"north", "south"}


def test_importance_job(client: TestClient, messy_csv: Path) -> None:
    job = _run(
        client, "importance", _upload(client, messy_csv), target="churned", methods="anova,rf", k=2
    )
    page = _page(client, job)
    assert page["title"] == "Which columns matter for churned" and not page["predictable"]
    tiles = _tiles(page)
    assert tiles["Columns worth keeping"] == "2" and tiles["Methods compared"] == "2"
    bars = page["visual"]["bars"]
    assert [b["value"] for b in bars] == sorted((b["value"] for b in bars), reverse=True)
    assert sum(b["tone"] == "picked" for b in bars) == 2


def test_drift_job_against_a_file_and_a_model(client: TestClient, tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    before = pd.DataFrame(
        {
            "age": rng.normal(40, 5, 400),
            "city": rng.choice(["A", "B"], 400),
            "left": rng.choice(["yes", "no"], 400),
        }
    )
    after = before.assign(age=before["age"] + 30)  # only this column moves
    before.to_csv(tmp_path / "before.csv", index=False)
    after.to_csv(tmp_path / "after.csv", index=False)
    old, new = _upload(client, tmp_path / "before.csv"), _upload(client, tmp_path / "after.csv")

    page = _page(client, _run(client, "drift", new, reference_upload=old))
    assert _tiles(page)["Verdict"] == "Major" and _tiles(page)["Columns that changed"] == "1"
    bars = page["visual"]["bars"]
    assert bars[0]["label"] == "age" and bars[0]["tone"] == "bad"
    assert all(bar["tone"] != "bad" for bar in bars[1:])

    model = _run(client, "train", old, target="left", models="nb", speed="quick")
    assert model["status"] == "done", model["error"]
    page = _page(client, _run(client, "drift", new, reference_run=model["result"]["run"]))
    assert _tiles(page)["Columns that changed"] == "1"


def test_training_results_show_the_baseline_as_a_line(client: TestClient, messy_csv: Path) -> None:
    job = _run(
        client,
        "train",
        _upload(client, messy_csv),
        target="churned",
        models="nb,tree",
        speed="quick",
    )
    page = _page(client, job)
    assert page["title"] == "Predicting churned" and "A simple guess" in _tiles(page)
    visual = page["visual"]
    assert len(visual["bars"]) == 2  # the do-nothing baseline isn't a bar
    assert sum(bar["tone"] == "best" for bar in visual["bars"]) == 1
    assert visual["lines"][0]["label"] == "A simple guess"
    assert any(model["run"] == job["result"]["run"] for model in client.get("/api/models").json())


# --- mistakes in the form ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("task", "options", "message"),
    [
        ("forecast", {}, "column to forecast"),
        ("importance", {}, "others should predict"),
        ("drift", {}, "what to compare against"),
        ("drift", {"reference_run": "nope"}, "No run called"),
        ("predict", {}, "Choose a model"),
        ("predict", {"model": "../secrets"}, "No run called"),
        ("bake", {}, "Unknown task"),
    ],
)
def test_incomplete_requests_are_explained(
    client: TestClient, iris_csv: Path, task: str, options: dict[str, Any], message: str
) -> None:
    body = {"task": task, "upload": _upload(client, iris_csv), "options": options}
    response = client.post("/api/jobs", json=body)
    assert response.status_code == 422
    assert message in response.json()["detail"]["message"]


@pytest.mark.parametrize("upload", [None, "0123456789ab", "../../../etc"])
def test_jobs_need_a_real_upload(client: TestClient, upload: str | None) -> None:
    response = client.post("/api/jobs", json={"task": "profile", "upload": upload, "options": {}})
    assert response.status_code == 422 and "pload" in response.json()["detail"]["message"]


@pytest.mark.parametrize(
    ("task", "options"),
    [
        ("cluster", {"k": "a few"}),
        ("anomaly", {"contamination": "lots"}),
        ("forecast", {"target": "petal width (cm)", "horizon": "soon"}),
        ("importance", {"target": "species", "k": "some"}),
    ],
)
def test_words_where_a_number_belongs(
    client: TestClient, iris_csv: Path, task: str, options: dict[str, Any]
) -> None:
    job = _run(client, task, _upload(client, iris_csv), **options)
    assert job["status"] == "failed"
    assert "isn't a number" in job["error"]["message"], job["error"]


# --- uploads that can't be read ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("blank.csv", b"", "is empty"),
        ("headers.csv", b"a,b\n", "is empty"),
        ("broken.json", b"{not json", "doesn't read as a table"),
        ("fake.xlsx", b"this is not a workbook", "doesn't read as a table"),
    ],
)
def test_bad_uploads(client: TestClient, name: str, content: bytes, message: str) -> None:
    response = client.post("/api/uploads", files={"file": (name, content, "text/csv")})
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert name in detail["message"] and message in detail["message"]
    assert detail["hint"]
    assert "/uploads/" not in str(detail)  # never the server's own paths


def test_unreadable_uploads_are_not_kept(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path / "runs"), base_url=LOCAL)
    client.post("/api/uploads", files={"file": ("blank.csv", b"", "text/csv")})
    assert not any((tmp_path / "runs" / ".web" / "uploads").iterdir())


def test_upload_size_limit(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path / "runs", max_upload_mb=1), base_url=LOCAL)
    big = b"a,b\n" + b"1,2\n" * 300_000
    response = client.post("/api/uploads", files={"file": ("big.csv", big, "text/csv")})
    assert response.status_code == 413 and "over 1 MB" in response.json()["detail"]["message"]
    assert not any((tmp_path / "runs" / ".web" / "uploads").iterdir())  # nothing left behind


def test_an_upload_name_cant_leave_its_folder(client: TestClient) -> None:
    for name in ("../../evil.csv", "..\\..\\evil.csv", "/tmp/evil.csv"):
        response = client.post("/api/uploads", files={"file": (name, b"a,b\n1,2\n", "text/csv")})
        assert response.status_code == 200, name
        saved = response.json()["name"]
        assert "/" not in saved and not saved.startswith("."), name


# --- pages that don't exist ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "/api/uploads/0123456789ab",
        "/api/uploads/not-an-id",
        "/api/jobs/0123456789ab",
        "/api/jobs/0123456789ab/files/predictions.csv",
        "/api/jobs/0123456789ab/preview/predictions.csv",
        "/api/runs/nope",
        "/api/runs/nope/files/run.json",
        "/api/runs/nope/preview/leaderboard.csv",
        "/api/runs/.web/files/uploads",
    ],
)
def test_missing_things_are_404(client: TestClient, url: str) -> None:
    assert client.get(url).status_code == 404


def test_a_damaged_run_still_has_a_page(client: TestClient, messy_csv: Path) -> None:
    job = _run(
        client, "train", _upload(client, messy_csv), target="churned", models="nb", speed="quick"
    )
    folder = client.app.state.workspace.runs / job["result"]["run"]  # type: ignore[attr-defined]
    (folder / "leaderboard.csv").write_text("something,else\n1,2\n")
    page = _page(client, job)
    assert page["visual"] is None and page["tiles"] and page["files"]


# --- the job runner -----------------------------------------------------------------------------------


def _job() -> jobs.Job:
    return jobs.Job(id="0123456789ab", task="profile", title="Test")


def test_a_crash_is_reported_not_raised() -> None:
    def work(job: jobs.Job) -> dict[str, Any]:
        raise ZeroDivisionError("oops")

    job = _job()
    jobs.run_job(job, work)
    assert job.status == "failed" and job.finished is not None
    assert job.error and "ZeroDivisionError: oops" in job.error["message"]
    assert any("ZeroDivisionError" in line for line in job.log)  # the details are in the log


def test_a_friendly_error_keeps_its_hint() -> None:
    def work(job: jobs.Job) -> dict[str, Any]:
        raise PlainMLError("No dates.", hint="Add one.")

    job = _job()
    jobs.run_job(job, work)
    assert job.error == {"message": "No dates.", "hint": "Add one."}


def test_long_logs_keep_the_newest_lines() -> None:
    from plainml.console import info

    job = _job()
    jobs.run_job(job, lambda j: [info(f"line {i}") for i in range(600)] and {})
    assert len(job.log) <= jobs.MAX_LOG_LINES and "line 599" in job.log[-1]


def test_old_finished_jobs_are_forgotten(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(jobs, "MAX_JOBS_KEPT", 3)
    runner = jobs.JobRunner()
    first = runner.submit("profile", "Test", lambda job: {})
    for _ in range(5):
        runner._queue.join()
        last = runner.submit("profile", "Test", lambda job: {})
    assert runner.get(first.id) is None and runner.get(last.id) is last
    assert len(runner.jobs) == 3


# --- starting the site ----------------------------------------------------------------------------------


@pytest.fixture()
def started(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record what would have been served, without opening a port."""
    import uvicorn

    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: calls.append(options))
    monkeypatch.delenv("PLAINML_WEB_TOKEN", raising=False)
    return calls


def test_run_web_is_local_by_default(
    started: list[dict[str, Any]], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    server.run_web(runs_dir=tmp_path / "runs", open_browser=False)
    assert started[0]["host"] == "127.0.0.1" and started[0]["port"] == 8765
    output = capsys.readouterr().out
    assert "http://localhost:8765" in output and "no token" not in output


def test_run_web_warns_when_anyone_can_reach_it(
    started: list[dict[str, Any]], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    server.run_web(host="0.0.0.0", runs_dir=tmp_path / "runs", open_browser=False)
    output = capsys.readouterr().out
    assert "no token" in output and "--allow-host" in output
    server.run_web(
        host="0.0.0.0",
        runs_dir=tmp_path / "runs",
        token="s3cret",
        allow_hosts=["my-box.local"],
        open_browser=False,
    )
    output = capsys.readouterr().out
    assert "no token" not in output and "s3cret" not in output
