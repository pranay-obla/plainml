"""The web app's API: uploads, jobs, runs, per-file downloads, and the optional token."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("multipart")

try:
    from fastapi.testclient import TestClient
except RuntimeError as exc:  # Starlette 1.10+ wants httpx2 for its test client
    pytest.skip(str(exc), allow_module_level=True)

from plainml.web.server import (
    STATIC,
    allowed_hosts_for,
    create_app,
    host_allowed,
    is_cross_site,
)

LOCAL = "http://localhost:8765"  # the app only answers to this machine's own names


@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    return TestClient(create_app(tmp_path / "runs"), base_url=LOCAL)


def _upload(client: TestClient, path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        response = client.post("/api/uploads", files={"file": (path.name, handle, "text/csv")})
    assert response.status_code == 200, response.text
    return response.json()


def _finish(client: TestClient, job: dict[str, Any], timeout: float = 120) -> dict[str, Any]:
    deadline = time.time() + timeout
    while job["status"] in ("queued", "running"):
        assert time.time() < deadline, f"job still {job['status']}: {job['stage']}"
        time.sleep(0.2)
        job = client.get(f"/api/jobs/{job['id']}").json()
    return job


def test_page_and_info(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200 and "plainml" in page.text
    if (STATIC / "index.html").is_file():  # the built website (otherwise: how to build it)
        for page_path in ("/new/", "/analyze/", "/jobs/", "/run/", "/runs/", "/predict/"):
            assert client.get(page_path).status_code == 200, page_path
        assert client.get("/worker.js").status_code == 200
    else:
        assert "isn't built" in page.text
    info = client.get("/api/info").json()
    assert info["needs_token"] is False and ".csv" in info["upload_types"]
    assert any(m["default"] for m in info["importance_methods"])


def test_example_datasets(client: TestClient) -> None:
    samples = client.get("/api/info").json()["samples"]
    assert [s["key"] for s in samples][:1] == ["churn"] and all(s["question"] for s in samples)
    summary = client.post("/api/samples/churn").json()
    assert summary["name"] == "churn.csv" and summary["rows"] == 1500
    assert summary["sample"]["task"] == "train"
    assert summary["sample"]["options"]["target"] == "churned"
    assert client.get(f"/api/uploads/{summary['id']}").json()["sample"]["key"] == "churn"
    assert client.post("/api/samples/nope").status_code == 404


def test_upload_summary(client: TestClient, messy_csv: Path) -> None:
    summary = _upload(client, messy_csv)
    assert summary["rows"] > 0 and summary["preview"]["rows"]
    kinds = {c["name"]: c["kind"] for c in summary["columns"]}
    assert kinds["signup"] == "datetime"
    assert summary["suggested_target"] == "churned"
    assert client.get(f"/api/uploads/{summary['id']}").json()["rows"] == summary["rows"]
    assert summary["sample"] is None
    bad = client.post(
        "/api/uploads", files={"file": ("notes.exe", b"MZ", "application/octet-stream")}
    )
    assert bad.status_code == 415


def test_train_job_run_and_files(client: TestClient, messy_csv: Path) -> None:
    upload = _upload(client, messy_csv)
    rejected = client.post(
        "/api/jobs", json={"task": "train", "upload": upload["id"], "options": {}}
    )
    assert (
        rejected.status_code == 422 and "column to predict" in rejected.json()["detail"]["message"]
    )
    job = client.post(
        "/api/jobs",
        json={
            "task": "train",
            "upload": upload["id"],
            "options": {"target": "churned", "speed": "quick"},
        },
    ).json()
    job = _finish(client, job)
    assert job["status"] == "done", job["error"]
    assert any("Training" in line for line in job["log"])  # console output was captured
    name = job["result"]["run"]
    run = client.get(f"/api/runs/{name}").json()
    assert run["predictable"] and run["report"] and run["tiles"][0]["value"]
    files = {f["name"]: f for f in run["files"]}
    assert {"report.html", "model.joblib", "leaderboard.csv"} <= set(files)
    assert run["files"][0]["name"] == "report.html"  # the report comes first
    download = client.get(files["model.joblib"]["download"])
    assert download.status_code == 200
    assert "attachment" in download.headers["content-disposition"]
    preview = client.get(files["leaderboard.csv"]["preview"]).json()
    assert preview["columns"] and preview["rows"]
    for sneaky in ("../../etc/passwd", "..%2F..%2Frun.json"):
        assert client.get(f"/api/runs/{name}/files/{sneaky}").status_code == 404
    assert client.get("/api/runs/..%2F/files/run.json").status_code == 404
    listed = client.get("/api/runs").json()
    assert listed[0]["run"] == name

    # predict with it, from the same upload
    predict = client.post(
        "/api/jobs",
        json={"task": "predict", "upload": upload["id"], "options": {"model": name, "proba": True}},
    ).json()
    predict = _finish(client, predict)
    assert predict["status"] == "done", predict["error"]
    result = predict["result"]
    assert result["kind"] == "output" and "predicted_churned" in result["preview"]["columns"]
    csv = client.get(result["files"][0]["download"])
    assert csv.status_code == 200 and b"predicted_churned" in csv.content


def test_output_tasks(client: TestClient, messy_csv: Path) -> None:
    upload = _upload(client, messy_csv)
    profile = _finish(
        client,
        client.post(
            "/api/jobs", json={"task": "profile", "upload": upload["id"], "options": {}}
        ).json(),
    )
    assert profile["status"] == "done" and profile["result"]["report"]
    assert client.get(profile["result"]["report"]).status_code == 200
    cleaned = _finish(
        client,
        client.post(
            "/api/jobs", json={"task": "clean", "upload": upload["id"], "options": {"impute": True}}
        ).json(),
    )
    assert cleaned["status"] == "done"
    data = client.get(cleaned["result"]["files"][0]["download"])
    frame = pd.read_csv(pd.io.common.BytesIO(data.content))
    assert len(frame) > 0


def test_failed_job_reports_the_error(client: TestClient, tmp_path: Path) -> None:
    path = tmp_path / "flat.csv"
    pd.DataFrame({"x": range(30), "y": ["same"] * 30}).to_csv(path, index=False)
    upload = _upload(client, path)
    job = _finish(
        client,
        client.post(
            "/api/jobs", json={"task": "train", "upload": upload["id"], "options": {"target": "y"}}
        ).json(),
    )
    assert job["status"] == "failed" and "same value" in job["error"]["message"]
    # the worker survives a failure
    ok = _finish(
        client,
        client.post(
            "/api/jobs", json={"task": "profile", "upload": upload["id"], "options": {}}
        ).json(),
    )
    assert ok["status"] == "done"


def test_token(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path / "runs", token="s3cret"), base_url=LOCAL)
    assert client.get("/api/info").json()["signed_in"] is False
    assert client.get("/api/runs").status_code == 401
    assert client.post("/api/login", json={"token": "nope"}).status_code == 401
    assert client.post("/api/login", json={"token": "s3cret"}).status_code == 200
    assert client.get("/api/runs").status_code == 200  # the cookie is now set


def test_job_log_is_plain_text_even_with_force_color(monkeypatch: pytest.MonkeyPatch) -> None:
    from plainml.console import console, info
    from plainml.web.jobs import Job, run_job

    monkeypatch.setattr(console, "_force_terminal", True)  # what FORCE_COLOR=1 does
    job = Job(id="0123456789ab", task="profile", title="Test")
    run_job(job, lambda j: (info("hello [b]there[/b]"), {"kind": "output"})[1])
    assert job.status == "done" and any("hello there" in line for line in job.log)
    assert not any("\x1b[" in line for line in job.log)
    assert console._force_terminal is True  # put back afterwards


# --- requests from other websites ---------------------------------------------------------

EVIL = {"origin": "https://evil.example", "sec-fetch-site": "cross-site"}


def test_other_websites_cant_post(client: TestClient, messy_csv: Path, tmp_path: Path) -> None:
    """A page on another site can make the browser post here; those requests are refused."""
    with messy_csv.open("rb") as handle:
        sent = client.post(
            "/api/uploads", files={"file": ("x.csv", handle, "text/csv")}, headers=EVIL
        )
    assert sent.status_code == 403
    assert "other websites" in sent.json()["detail"]["message"]
    assert not any((tmp_path / "runs" / ".web" / "uploads").iterdir())  # nothing was written
    assert client.post("/api/samples/churn", headers=EVIL).status_code == 403
    no_fetch_metadata = {"origin": "http://evil.example:8765"}  # an older browser
    assert client.post("/api/samples/churn", headers=no_fetch_metadata).status_code == 403
    assert client.post("/api/samples/churn", headers={"origin": "null"}).status_code == 403
    # reading is still fine: the browser won't show another site what comes back
    assert client.get("/api/runs", headers=EVIL).status_code == 200

    # the site's own pages, and programs that send no Origin, still work
    own = {"origin": LOCAL, "sec-fetch-site": "same-origin"}
    assert client.post("/api/samples/churn", headers=own).status_code == 200
    assert client.post("/api/samples/churn", headers={"origin": LOCAL}).status_code == 200
    assert client.post("/api/samples/churn").status_code == 200


def test_only_known_host_names_are_answered(client: TestClient) -> None:
    """DNS rebinding: a page on evil.example re-points its name at 127.0.0.1 to read the runs."""
    rebound = client.get("/api/runs", headers={"host": "evil.example:8765"})
    assert rebound.status_code == 400 and "--allow-host" in rebound.json()["detail"]["hint"]
    assert client.get("/", headers={"host": "evil.example:8765"}).status_code == 400
    for host in ("localhost:8765", "127.0.0.1:8765", "[::1]:8765", "app.localhost:3000"):
        assert client.get("/api/info", headers={"host": host}).status_code == 200, host


def test_any_host_when_listening_everywhere(tmp_path: Path) -> None:
    client = TestClient(
        create_app(tmp_path / "runs", allowed_hosts=None), base_url="http://my-box:8765"
    )
    assert client.get("/api/info").status_code == 200
    # other websites still can't post
    assert client.post("/api/samples/churn", headers=EVIL).status_code == 403


def test_sign_in_cookie_is_secure_over_https(tmp_path: Path) -> None:
    client = TestClient(create_app(tmp_path / "runs", token="s3cret"), base_url=LOCAL)
    plain = client.post("/api/login", json={"token": "s3cret"})
    assert "secure" not in plain.headers["set-cookie"].lower()
    proxied = client.post(
        "/api/login", json={"token": "s3cret"}, headers={"x-forwarded-proto": "https"}
    )
    assert "secure" in proxied.headers["set-cookie"].lower()
    assert client.post("/api/login", json={"token": "s3cret"}, headers=EVIL).status_code == 403


def test_allowed_hosts_for() -> None:
    assert allowed_hosts_for("127.0.0.1") == {"localhost", "127.0.0.1", "::1"}
    assert allowed_hosts_for("192.168.1.5") == {"localhost", "127.0.0.1", "::1", "192.168.1.5"}
    assert allowed_hosts_for("0.0.0.0") is None
    assert allowed_hosts_for("0.0.0.0", ["My-Box.local:8765"]) == {
        "localhost",
        "127.0.0.1",
        "::1",
        "my-box.local",
    }
    assert host_allowed("LOCALHOST:8765", allowed_hosts_for("127.0.0.1"))
    assert not host_allowed(None, allowed_hosts_for("127.0.0.1"))
    assert host_allowed("anything", None)


@pytest.mark.parametrize(
    ("headers", "cross"),
    [
        ({}, False),  # curl, Python
        ({"sec-fetch-site": "same-origin", "origin": "https://evil.example"}, False),
        ({"sec-fetch-site": "none"}, False),  # typed into the address bar
        ({"sec-fetch-site": "cross-site"}, True),
        ({"sec-fetch-site": "same-site", "origin": "http://other.localhost"}, True),
        ({"origin": "http://localhost:8765", "host": "localhost:8765"}, False),
        ({"origin": "https://plainml.example", "host": "plainml.example:443"}, False),
        (
            {
                "origin": "https://space.hf.space",
                "host": "10.0.0.3:7860",
                "x-forwarded-host": "space.hf.space",
            },
            False,
        ),
        ({"origin": "http://localhost:3000", "host": "localhost:8765"}, True),
        ({"origin": "null", "host": "localhost:8765"}, True),
    ],
)
def test_is_cross_site(headers: dict[str, str], cross: bool) -> None:
    assert is_cross_site(headers) is cross


def test_train_job_with_a_group_split(client: TestClient, tmp_path: Path) -> None:
    path = tmp_path / "visits.csv"
    customers = [f"C{i:02d}" for i in range(12) for _ in range(5)]
    pd.DataFrame(
        {
            "customer_id": customers,
            "spend": [(i * 7) % 23 for i in range(60)],
            "churned": ["yes", "no"] * 30,
        }
    ).to_csv(path, index=False)
    upload = _upload(client, path)
    job = _finish(
        client,
        client.post(
            "/api/jobs",
            json={
                "task": "train",
                "upload": upload["id"],
                "options": {
                    "target": "churned",
                    "speed": "quick",
                    "group": "customer_id",
                    "time": "",
                },
            },
        ).json(),
    )
    assert job["status"] == "done", job["error"]
    run = client.get(f"/api/runs/{job['result']['run']}/files/run.json").json()
    assert run["split"]["method"] == "group" and run["split"]["by"] == "customer_id"
