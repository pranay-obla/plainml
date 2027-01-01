"""``plainml web``: a local website for everything plainml does.

Upload a file, pick what to do with it (train, cluster, find anomalies, forecast, rank
columns, check drift, profile, clean or predict), watch it run, then read the results and
download any of the files one by one.

The page is plain HTML/CSS/JS in ``static/``; this module is its JSON API:

    GET  /api/info                     version, what's installed, whether a token is needed
    POST /api/login                    {"token": ...} sets a cookie (only with --token)
    POST /api/uploads                  multipart file -> column summary and preview
    GET  /api/uploads/{id}             the same summary again
    POST /api/samples/{key}            an example dataset, as if uploaded, with its suggested task
    POST /api/jobs                     {"task", "upload", "options"} -> a queued job
    GET  /api/jobs/{id}?log_from=N     status, stage, progress, new log lines, result
    GET  /api/jobs/{id}/files/{path}   a file a job wrote (predictions, cleaned data...)
    GET  /api/runs                     saved runs, newest first
    GET  /api/runs/{run}               one run: headline numbers and its files
    GET  /api/runs/{run}/files/{path}  a run's file (add ?download=1 to save it)
    GET  /api/runs/{run}/preview/{path} the first rows of a CSV, as JSON
    GET  /api/models                   runs whose model can predict

The same functions also run inside the browser (``plainml.web.browser``) for the static,
serverless version of the site, so both behave the same.

Requests from other websites are refused, because the user's browser will send them:

- **Host check.** Only requests addressed to this machine by a known name (localhost, the
  address it listens on, or ``--allow-host`` names) are answered. That stops DNS rebinding,
  where a page on attacker.example re-points its own name at 127.0.0.1 to read the runs.
- **Origin check.** Uploads, jobs and sign-ins (every POST) must come from the site's own
  pages. That stops a page on another site from posting files or starting jobs here.
"""

# No `from __future__ import annotations` here: FastAPI reads the endpoint annotations
# at runtime, and Request/UploadFile are imported inside create_app.
import json
import math
import os
import re
import secrets
import shutil
import uuid
from collections.abc import Iterable, Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from plainml import __version__, datasets
from plainml.console import esc, fmt_num, fmt_pct, info, note, parse_duration
from plainml.errors import PlainMLError, is_installed, require
from plainml.importance import METHODS
from plainml.io import READERS, load_data
from plainml.runs import (
    DEFAULT_RUNS_DIR,
    MODEL_FILE,
    REPORT_FILE,
    RUN_FILE,
    list_runs,
    read_json,
)
from plainml.schema import Kind, infer_column
from plainml.web.jobs import Job, JobRunner

STATIC = Path(__file__).with_name("static")  # the built website (frontend/, `npm run build`)
NOT_BUILT = """<!doctype html><meta charset="utf-8"><title>plainml</title>
<body style="font:16px/1.6 system-ui,sans-serif;max-width:640px;margin:12vh auto;padding:0 16px">
<h1>plainml's website isn't built</h1>
<p>This plainml comes from a source checkout without the website's files. Build them with Node.js:</p>
<pre>cd frontend &amp;&amp; npm ci &amp;&amp; npm run build</pre>
<p>Or install plainml from PyPI, which includes them: <code>pip install "plainml[web]"</code>.
The API itself is running.</p></body>"""
WEB_DIR = ".web"  # inside the runs folder: uploads and job outputs
COOKIE = "plainml_token"
PREVIEW_ROWS = 50
UPLOAD_SUFFIXES = sorted(READERS)
TARGET_NAMES = (
    "target", "label", "y", "class", "outcome", "churn", "churned", "price", "sales",
    "revenue", "survived", "default", "fraud", "is_fraud", "species", "quality",
)  # fmt: skip

# What each file is, in the order files are listed (unlisted files come last).
FILES = {
    REPORT_FILE: ("Report", "Charts and plain-English explanations"),
    "forecast.csv": ("Forecast", "Future values with an 80% range"),
    "predictions.csv": ("Predictions", "Your rows with the model's predictions"),
    "clustered.csv": ("Rows with clusters", "Your rows with the cluster each one belongs to"),
    "scored.csv": ("Rows with anomaly scores", "Your rows scored, with the unusual ones flagged"),
    "rankings.csv": ("Column rankings", "Every column's rank under each method"),
    "selected_columns.txt": ("Selected columns", "The columns worth keeping, one per line"),
    "drift.csv": ("Drift by column", "How much each column changed, and how"),
    "cleaned.csv": ("Cleaned data", "Your data after cleaning"),
    "profile.html": ("Data profile", "Every column summarised, with warnings"),
    MODEL_FILE: ("Model", "The trained model, for plainml predict or joblib.load"),
    "model_card.md": ("Model card", "A one-page summary to share with the model"),
    "leaderboard.csv": ("Leaderboard", "Every model's scores"),
    "holdout_predictions.csv": ("Test predictions", "Held-out rows, actual vs predicted"),
    "importance.csv": ("Column importance", "How much each column matters to the model"),
    "config.yaml": ("Config", "The settings, to rerun this training exactly"),
    "evaluation.json": ("Evaluation data", "The numbers behind the report's charts"),
    RUN_FILE: ("Run details", "Settings, scores and library versions"),
}
PREDICTABLE = ("train", "tune", "cluster", "anomaly", "forecast")
TASK_TITLES = {
    "train": "Train a model",
    "cluster": "Find groups",
    "anomaly": "Find anomalies",
    "forecast": "Forecast",
    "importance": "Rank columns",
    "drift": "Check drift",
    "profile": "Profile data",
    "clean": "Clean data",
    "predict": "Predict",
}


def _plain(value: Any) -> Any:
    """A JSON-safe version of a cell value."""
    if value is None:
        return None
    if isinstance(value, (np.generic,)):
        value = value.item()
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if isinstance(value, (pd.Timestamp, datetime, date)):
        return None if pd.isna(value) else str(value).removesuffix(" 00:00:00")
    if isinstance(value, (int, str, bool)):
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def table_json(frame: pd.DataFrame, rows: int = PREVIEW_ROWS) -> dict[str, Any]:
    head = frame.head(rows)
    return {
        "columns": [str(c) for c in head.columns],
        "rows": [[_plain(v) for v in row] for row in head.itertuples(index=False)],
        "total": int(frame.attrs.get("rows_written", len(frame))),
    }


def _safe_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._ -]+", "_", Path(name).name).strip(" .") or "data"
    return cleaned[:120]


class Workspace:
    """Where the app keeps its files: runs in ``runs_dir``, uploads and outputs in ``.web``."""

    def __init__(self, runs_dir: str | Path):
        self.runs = Path(runs_dir).expanduser().resolve()
        self.uploads = self.runs / WEB_DIR / "uploads"
        self.outputs = self.runs / WEB_DIR / "outputs"
        for folder in (self.uploads, self.outputs):
            folder.mkdir(parents=True, exist_ok=True)

    def run_dir(self, name: str) -> Path:
        if not name or "/" in name or "\\" in name or name.startswith("."):
            raise PlainMLError(f"No run called '{name}'.")
        path = self.runs / name
        if not (path / RUN_FILE).is_file():
            raise PlainMLError(f"No run called '{name}'.")
        return path

    def upload_path(self, upload_id: str) -> Path:
        if not re.fullmatch(r"[0-9a-f]{12}", upload_id or ""):
            raise PlainMLError("Unknown upload. Upload the file again.")
        folder = self.uploads / upload_id
        meta = folder / "upload.json"
        if not meta.is_file():
            raise PlainMLError("Unknown upload. Upload the file again.")
        return folder / read_json(meta)["file"]

    def output_dir(self, job_id: str) -> Path:
        folder = self.outputs / job_id
        folder.mkdir(parents=True, exist_ok=True)
        return folder


def inside(folder: Path, relative: str) -> Path:
    """``folder/relative``, refusing anything that escapes the folder."""
    path = (folder / relative).resolve()
    if folder.resolve() not in path.parents or not path.is_file():
        raise PlainMLError(f"No file '{relative}'.")
    return path


def file_list(folder: Path, base_url: str) -> list[dict[str, Any]]:
    order = list(FILES)
    found = [p for p in folder.rglob("*") if p.is_file() and not p.name.startswith(".")]
    found = [p for p in found if p.name != "upload.json"]
    found.sort(key=lambda p: (order.index(p.name) if p.name in order else len(order), str(p)))
    files = []
    for path in found:
        relative = path.relative_to(folder).as_posix()
        label, description = FILES.get(path.name, (path.name, ""))
        if path.parent != folder and path.suffix == ".joblib":
            label, description = f"Model: {path.stem}", "Another trained model from the leaderboard"
        files.append(
            {
                "path": relative,
                "name": path.name,
                "label": label,
                "description": description,
                "size": path.stat().st_size,
                "type": path.suffix.lstrip(".").lower(),
                "url": f"{base_url}/files/{relative}",
                "download": f"{base_url}/files/{relative}?download=1",
                "preview": f"{base_url}/preview/{relative}"
                if path.suffix in (".csv", ".tsv")
                else None,
            }
        )
    return files


def suggest_target(columns: list[dict[str, Any]]) -> str | None:
    usable = [c for c in columns if c["kind"] in (Kind.NUMERIC, Kind.CATEGORICAL)]
    for column in usable:
        name = column["name"].lower().strip()
        if name in TARGET_NAMES or name.startswith(("is_", "has_")):
            return str(column["name"])
    return str(usable[-1]["name"]) if usable else None


def summarize_upload(path: Path, upload_id: str) -> dict[str, Any]:
    frame = load_data(path)
    sample = frame.sample(20_000, random_state=0) if len(frame) > 20_000 else frame
    columns = []
    for name in frame.columns:
        column = infer_column(sample[name])
        columns.append(
            {
                "name": str(name),
                "kind": column.kind,
                "missing_pct": round(float(frame[name].isna().mean()) * 100, 1),
                "unique": int(column.n_unique),
                "examples": [str(v) for v in column.examples[:3]],
                "note": column.note,
            }
        )
    return {
        "id": upload_id,
        "name": path.name,
        "size": path.stat().st_size,
        "rows": len(frame),
        "columns": columns,
        "preview": table_json(frame, 30),
        "suggested_target": suggest_target(columns),
        "date_columns": [c["name"] for c in columns if c["kind"] == Kind.DATETIME],
    }


# --- summaries of runs -----------------------------------------------------------------------


def _tile(label: str, value: Any, sub: str | None = None) -> dict[str, Any]:
    return {"label": label, "value": value, "sub": sub}


def run_tiles(run: dict[str, Any], evaluation: dict[str, Any]) -> list[dict[str, Any]]:
    kind = run.get("kind", "train")
    best = run.get("best") or {}
    data = run.get("data") or {}
    rows = f"{data.get('rows', 0):,} rows"
    if kind in ("train", "tune"):
        # plain labels first; the technical name and its direction stay in the line under each
        metric = run.get("metric_label", run.get("metric", "score"))
        better = "lower" if str(run.get("metric", "")).lower() in LOWER_IS_BETTER else "higher"
        holdout = (best.get("holdout") or {}).get(run.get("metric"))
        spread = f", ± {fmt_num(best.get('cv_std'))}" if best.get("cv_std") is not None else ""
        tiles = [
            _tile("Score on unseen rows", fmt_num(holdout), f"{metric}, {better} is better"),
            _tile("Best model", best.get("name")),
            _tile(
                "Score while comparing",
                fmt_num(best.get("cv_score")),
                f"{metric}, cross-validated{spread}",
            ),
        ]
        baseline = run.get("baseline") or {}
        if baseline.get("cv_score") is not None:
            tiles.append(
                _tile("A simple guess", fmt_num(baseline["cv_score"]), "every model should beat it")
            )
        return tiles
    if kind == "forecast":
        options = run.get("options") or {}
        tiles = [
            _tile("Typical error", fmt_num(best.get("score")), "off by this much on average (MAE)"),
            _tile("Best model", best.get("name")),
            _tile("Looks ahead", f"{options.get('horizon')} {evaluation.get('unit', 'period')}s"),
        ]
        if options.get("groups"):
            tiles.append(
                _tile("Forecasts", str(options["groups"]), f"one per {options.get('group')}")
            )
        return tiles
    if kind == "cluster":
        return [
            _tile("Groups found", str(best.get("k"))),
            _tile("Method", best.get("name")),
            _tile(
                "How distinct they are",
                fmt_num(best.get("score")),
                "silhouette, −1 to 1, higher is clearer",
            ),
            _tile("Rows", f"{data.get('rows', 0):,}"),
        ]
    if kind == "anomaly":
        return [
            _tile(
                "Unusual rows",
                f"{best.get('flagged', 0):,}",
                fmt_pct(best.get("share") or 0, 1) + " of rows",
            ),
            _tile("Methods", best.get("name")),
            _tile("Rows checked", f"{data.get('rows', 0):,}"),
        ]
    if kind == "importance":
        selected = best.get("selected") or []
        return [
            _tile(
                "Columns worth keeping",
                str(len(selected)),
                ", ".join(selected[:4]) + (" …" if len(selected) > 4 else ""),
            ),
            _tile(
                "Score with only them",
                fmt_num(best.get("score")),
                str(run.get("metric_label") or "") or None,
            ),
            _tile("Methods compared", str(len(run.get("methods") or []))),
            _tile("Data", rows),
        ]
    if kind == "drift":
        verdict = str(best.get("name", "")).capitalize()
        drifted = evaluation.get("drifted") or []
        return [
            _tile("Verdict", verdict or "—"),
            _tile(
                "Columns that changed", str(len(drifted)), ", ".join(map(str, drifted[:4])) or None
            ),
            _tile("New data", rows),
        ]
    return [_tile("Rows", rows)]


LOWER_IS_BETTER = {"log_loss", "rmse", "mae", "mape", "mse", "hamming"}
MAX_BARS = 15


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _bars_visual(
    title: str, caption: str, value_label: str, bars: list[dict[str, Any]], **extra: Any
) -> dict[str, Any] | None:
    bars = [b for b in bars if b["value"] is not None][:MAX_BARS]
    if not bars:
        return None
    return {
        "type": "bars",
        "title": title,
        "caption": caption,
        "value_label": value_label,
        "bars": bars,
        **extra,
    }


def run_visual(
    folder: Path, run: dict[str, Any], evaluation: dict[str, Any]
) -> dict[str, Any] | None:
    """The data behind a run's 3D view on the website, or None when there's nothing to draw."""
    kind = run.get("kind", "train")
    try:
        if kind in ("train", "tune") and (folder / "leaderboard.csv").is_file():
            metric = str(run.get("metric") or "")
            board = pd.read_csv(folder / "leaderboard.csv")
            if metric not in board.columns:
                return None
            if "status" in board.columns:
                board = board[board["status"].fillna("ok") == "ok"]
            if "key" in board.columns:  # the do-nothing baseline is drawn as a line instead
                board = board[board["key"] != "baseline"]
            best = (run.get("best") or {}).get("name")
            label = run.get("metric_label", metric)
            lower = metric in LOWER_IS_BETTER
            baseline = _finite((run.get("baseline") or {}).get("cv_score"))
            return _bars_visual(
                "Every model, side by side",
                f"Each model's score while comparing ({label}, cross-validated; {'lower' if lower else 'higher'} is better)."
                + (" The dashed line is a do-nothing baseline." if baseline is not None else ""),
                str(label),
                [
                    {
                        "label": str(row["model"]),
                        "value": _finite(row[metric]),
                        "tone": "best" if row["model"] == best else "plain",
                        "note": "the winner" if row["model"] == best else None,
                    }
                    for _, row in board.iterrows()
                ],
                lines=[{"value": baseline, "label": "A simple guess"}]
                if baseline is not None
                else [],
                lower_is_better=lower,
            )
        if kind == "importance" and (folder / "rankings.csv").is_file():
            table = pd.read_csv(folder / "rankings.csv")
            if "consensus_score" not in table.columns:
                return None
            table = table.sort_values("consensus_score", ascending=False)
            picked = "selected" in table.columns
            return _bars_visual(
                "Which columns matter",
                f"Consensus importance across {len(run.get('methods') or [])} methods, from 0 to 1."
                + (" Highlighted columns are worth keeping." if picked else ""),
                "Consensus importance",
                [
                    {
                        "label": str(row["column"]),
                        "value": _finite(row["consensus_score"]),
                        "tone": "picked" if picked and bool(row["selected"]) else "plain",
                        "note": "worth keeping" if picked and bool(row["selected"]) else None,
                    }
                    for _, row in table.iterrows()
                ],
            )
        if kind == "drift" and (folder / "drift.csv").is_file():
            table = pd.read_csv(folder / "drift.csv")
            if "psi" not in table.columns:
                return None
            table = table.sort_values("psi", ascending=False)
            tones = {"major": "bad", "moderate": "warn"}
            return _bars_visual(
                "How much each column changed",
                "Population Stability Index per column: under 0.1 is stable, over 0.25 is a major change.",
                "PSI",
                [
                    {
                        "label": str(row["column"]),
                        "value": _finite(row["psi"]) or 0.0,
                        "tone": tones.get(str(row["status"]), "plain"),
                        "note": str(row["status"]),
                    }
                    for _, row in table.iterrows()
                ],
                lines=[{"value": 0.1, "label": "Moderate"}, {"value": 0.25, "label": "Major"}],
            )
        if kind == "cluster" and evaluation.get("projection"):
            projection = evaluation["projection"]
            labels = [int(v) for v in projection["labels"]]
            names = {
                p["cluster"]: p.get("label", f"Group {p['cluster']}")
                for p in evaluation.get("profiles") or []
            }
            order = sorted(set(labels))
            position = {label: i for i, label in enumerate(order)}
            return {
                "type": "points",
                "title": "The groups, in 3D",
                "caption": "Every row squeezed onto three axes (PCA). Groups that overlap here may still differ in the full data.",
                "x": projection["x"],
                "y": projection["y"],
                "z": projection.get("z") or [0.0] * len(labels),
                "group": [position[v] for v in labels],
                "groups": [
                    ("Noise" if v == -1 else str(names.get(v, f"Group {v}"))) for v in order
                ],
            }
        if kind == "anomaly" and evaluation.get("projection"):
            projection = evaluation["projection"]
            return {
                "type": "points",
                "title": "Unusual rows, in 3D",
                "caption": "Every flagged row and a sample of the rest, squeezed onto three axes (PCA).",
                "x": projection["x"],
                "y": projection["y"],
                "z": projection["z"],
                "group": projection["flag"],
                "groups": ["Typical rows", "Unusual rows"],
                "size": projection["flag"],
                "hover": [f"Anomaly score {s:.2f}" for s in projection["score"]],
            }
        if kind == "forecast" and evaluation.get("forecast"):

            def lane(name: str, history: dict[str, Any], future: dict[str, Any]) -> dict[str, Any]:
                return {
                    "name": name,
                    "history": {"x": history["x"], "y": history["y"]},
                    "forecast": {
                        "x": future["x"],
                        "y": future["y"],
                        "lower": future.get("lo"),
                        "upper": future.get("hi"),
                    },
                }

            groups = evaluation.get("groups") or []
            lanes = [lane(str(g["name"]), g["history"], g["forecast"]) for g in groups[:6]]
            if not lanes:
                lanes = [
                    lane(str(run.get("target")), evaluation["history"], evaluation["forecast"])
                ]
            return {
                "type": "series",
                "title": "History and forecast" + (", one lane per series" if groups else ""),
                "caption": "Recent history, then the forecast with its 80% range."
                + (" All lanes share one scale." if len(lanes) > 1 else ""),
                "value_label": str(run.get("target")),
                "lanes": lanes,
            }
    except (KeyError, ValueError, TypeError, OSError):
        return None  # an older or unusual run: the page still shows everything else
    return None


def run_summary(ws: Workspace, name: str) -> dict[str, Any]:
    folder = ws.run_dir(name)
    run = read_json(folder / RUN_FILE)
    evaluation_path = folder / "evaluation.json"
    evaluation = read_json(evaluation_path) if evaluation_path.is_file() else {}
    if (folder / "drift.csv").is_file():
        by_column = pd.read_csv(folder / "drift.csv")
        evaluation["drifted"] = by_column.loc[by_column["status"] != "stable", "column"].tolist()
    base = f"/api/runs/{name}"
    kind = run.get("kind", "train")
    source = Path(str((run.get("data") or {}).get("source", ""))).name
    target = run.get("target")
    title = {
        "train": f"Predicting {target}",
        "tune": f"Predicting {target} (tuned)",
        "forecast": f"Forecasting {target}",
        "cluster": "Groups in the data",
        "anomaly": "Unusual rows",
        "importance": f"Which columns matter for {target}",
        "drift": "Has the data changed?",
    }.get(kind, name)
    sentences = evaluation.get("sentences") or evaluation.get("insights") or []
    return {
        "name": name,
        "kind": kind,
        "title": title,
        "subtitle": " · ".join(
            x
            for x in (run.get("task_label"), source, run.get("created", "")[:16].replace("T", " "))
            if x
        ),
        "tiles": run_tiles(run, evaluation),
        "sentences": [str(s) for s in sentences[:6]],
        "files": file_list(folder, base),
        "report": f"{base}/files/{REPORT_FILE}" if (folder / REPORT_FILE).is_file() else None,
        "predictable": kind in PREDICTABLE and (folder / MODEL_FILE).is_file(),
        "visual": run_visual(folder, run, evaluation),
    }


# --- running tasks -------------------------------------------------------------------------------


def _columns(value: Any) -> list[str] | None:
    if not value:
        return None
    items = value if isinstance(value, list) else str(value).split(",")
    return [str(v).strip() for v in items if str(v).strip()] or None


def _number(value: Any, kind: type = float) -> Any:
    if value in (None, "", "auto"):
        return None
    try:
        return kind(value)
    except (TypeError, ValueError) as exc:
        raise PlainMLError(f"'{value}' isn't a number.") from exc


def build_work(ws: Workspace, task: str, upload: str | None, options: dict[str, Any]) -> Any:
    """Check the request and return the function the job will run."""
    if task not in TASK_TITLES:
        raise PlainMLError(f"Unknown task '{task}'.")
    data = ws.upload_path(upload) if upload else None
    if data is None and task not in ("predict",):
        raise PlainMLError("Upload a data file first.")
    target = options.get("target") or None
    private = bool(options.get("private"))
    out = str(ws.runs)

    def ran(result: Any) -> dict[str, Any]:
        return {"kind": "run", "run": Path(result.run_dir).name}

    if task == "train":
        if not target:
            raise PlainMLError("Pick the column to predict.")
        speed = options.get("speed", "standard")
        settings: dict[str, Any] = {
            "quick": speed == "quick",
            "thorough": speed == "thorough",
            "private": private,
            "calibrate": bool(options.get("calibrate")),
            "log_target": bool(options.get("log_target")),
            "drop": _columns(options.get("drop")) or [],
            "models": _columns(options.get("models")),
            "metric": options.get("metric") or None,
            "task": options.get("task") or None,
            "time_budget": parse_duration(options.get("time_budget") or None),
            "group": options.get("group") or None,
            "time": options.get("time") or None,
            "out_dir": out,
        }

        def work(job: Job) -> dict[str, Any]:
            from plainml.training import train

            def progress(fraction: float, message: str) -> None:
                job.progress = max(0.02, min(0.97, fraction))
                job.stage = message
                job.touch()

            return ran(
                train(
                    str(data),
                    target,
                    progress=progress,
                    **{k: v for k, v in settings.items() if v is not None},
                )
            )

        return work
    if task == "cluster":

        def work(job: Job) -> dict[str, Any]:
            from plainml.clustering import cluster

            k = options.get("k") or "auto"
            return ran(
                cluster(
                    str(data),
                    k=k if k == "auto" else _number(k, int),
                    drop=_columns(options.get("drop")),
                    private=private,
                    out_dir=out,
                )
            )

        return work
    if task == "anomaly":

        def work(job: Job) -> dict[str, Any]:
            from plainml.anomaly import detect_anomalies

            share = _number(options.get("contamination"))
            return ran(
                detect_anomalies(
                    str(data),
                    contamination=share / 100 if share else "auto",
                    label=options.get("label") or None,
                    drop=_columns(options.get("drop")),
                    private=private,
                    out_dir=out,
                )
            )

        return work
    if task == "forecast":
        if not target:
            raise PlainMLError("Pick the column to forecast.")

        def work(job: Job) -> dict[str, Any]:
            from plainml.forecasting import forecast

            return ran(
                forecast(
                    str(data),
                    target,
                    date=options.get("date") or None,
                    horizon=_number(options.get("horizon"), int),
                    freq=options.get("freq") or None,
                    agg=options.get("agg") or "sum",
                    group=options.get("group") or None,
                    inputs=_columns(options.get("inputs")),
                    country=options.get("country") or None,
                    out_dir=out,
                )
            )

        return work
    if task == "importance":
        if not target:
            raise PlainMLError("Pick the column the others should predict.")

        def work(job: Job) -> dict[str, Any]:
            from plainml.importance import feature_importance

            def progress(fraction: float, message: str) -> None:
                job.progress = max(0.02, min(0.97, fraction))
                job.stage = message
                job.touch()

            return ran(
                feature_importance(
                    str(data),
                    target,
                    methods=_columns(options.get("methods")),
                    k=_number(options.get("k"), int),
                    drop=_columns(options.get("drop")),
                    private=private,
                    out_dir=out,
                    progress=progress,
                )
            )

        return work
    if task == "drift":
        reference_run = options.get("reference_run")
        reference_upload = options.get("reference_upload")
        if reference_run:
            reference: Any = ws.run_dir(reference_run)
        elif reference_upload:
            reference = ws.upload_path(reference_upload)
        else:
            raise PlainMLError("Choose what to compare against: a trained model or another file.")

        def work(job: Job) -> dict[str, Any]:
            from plainml.drift import check_drift

            return ran(check_drift(str(reference), str(data), target=target, out_dir=out))

        return work
    if task == "profile":

        def work(job: Job) -> dict[str, Any]:
            from plainml.profiling import profile
            from plainml.report import write_profile_report

            folder = ws.output_dir(job.id)
            result = profile(str(data), target)
            write_profile_report(folder / "profile.html", result)
            summary = result.to_dict()
            return output_result(
                job,
                folder,
                "Data profile",
                [
                    _tile("Rows", f"{summary['n_rows']:,}"),
                    _tile(
                        "Columns",
                        str(summary["n_cols"]),
                        f"{len(result.schema.features)} usable as inputs",
                    ),
                    _tile("Duplicate rows", f"{summary['n_duplicates']:,}"),
                    _tile("Warnings", str(len(result.warnings))),
                ],
                report="profile.html",
            )

        return work
    if task == "clean":

        def work(job: Job) -> dict[str, Any]:
            from plainml.cleaning import clean

            folder = ws.output_dir(job.id)
            before = load_data(str(data))
            cleaned = clean(
                str(data),
                output=folder / "cleaned.csv",
                target=target,
                drop_duplicates=options.get("drop_duplicates", True),
                impute=bool(options.get("impute")),
                outliers=options.get("outliers") or "none",
                encode=bool(options.get("encode")),
            )
            return output_result(
                job,
                folder,
                "Cleaned data",
                [
                    _tile("Rows", f"{len(cleaned):,}", f"{len(before) - len(cleaned):,} removed"),
                    _tile("Columns", str(cleaned.shape[1]), f"was {before.shape[1]}"),
                    _tile(
                        "Blank cells",
                        f"{int(cleaned.isna().sum().sum()):,}",
                        f"was {int(before.isna().sum().sum()):,}",
                    ),
                ],
                preview=table_json(cleaned),
            )

        return work
    # predict
    model_run = options.get("model")
    if not model_run:
        raise PlainMLError("Choose a model to predict with.")
    model_dir = ws.run_dir(model_run)
    kind = read_json(model_dir / RUN_FILE).get("kind")
    if data is None and kind != "forecast":
        raise PlainMLError("Upload the rows to predict.")

    def predict_work(job: Job) -> dict[str, Any]:
        from plainml.predicting import predict

        folder = ws.output_dir(job.id)
        frame = predict(
            model_dir,
            str(data) if data is not None else None,
            output=folder / "predictions.csv",
            proba=bool(options.get("proba")),
            horizon=_number(options.get("horizon"), int),
        )
        if kind == "forecast":
            (folder / "predictions.csv").rename(folder / "forecast.csv")
        made = [c for c in frame.columns if str(c).startswith(("predicted_", "probability_"))]
        made += [
            c
            for c in (
                "confidence",
                "cluster",
                "anomaly_score",
                "is_anomaly",
                "forecast",
                "lower_80",
                "upper_80",
            )
            if c in frame.columns
        ]
        shown = frame[[*[c for c in frame.columns if c not in made][:4], *made]]
        tiles = [
            _tile("Rows forecast" if kind == "forecast" else "Rows predicted", f"{len(frame):,}"),
            _tile("Model", model_run),
        ]
        return output_result(job, folder, "Predictions", tiles, preview=table_json(shown))

    return predict_work


def output_result(
    job: Job,
    folder: Path,
    title: str,
    tiles: list[dict[str, Any]],
    preview: dict[str, Any] | None = None,
    report: str | None = None,
) -> dict[str, Any]:
    base = f"/api/jobs/{job.id}"
    return {
        "kind": "output",
        "title": title,
        "tiles": tiles,
        "files": file_list(folder, base),
        "preview": preview,
        "report": f"{base}/files/{report}" if report else None,
    }


# --- the API's answers, shared by the server and the in-browser version -----------------------------


def info_payload(
    ws: Workspace,
    *,
    needs_token: bool = False,
    signed_in: bool = True,
    max_upload_mb: int = 500,
    mode: str = "server",
) -> dict[str, Any]:
    return {
        "version": __version__,
        "mode": mode,
        "needs_token": needs_token,
        "signed_in": signed_in,
        "runs_dir": str(ws.runs),
        "upload_types": UPLOAD_SUFFIXES,
        "importance_methods": [
            {
                "key": m.key,
                "label": m.label,
                "about": m.about,
                "default": m.default,
                "family": m.family,
            }
            for m in METHODS
        ],
        "max_upload_mb": max_upload_mb,
        "samples": [sample.to_dict() for sample in datasets.SAMPLES.values()],
        "installed": {
            name: is_installed(module)
            for name, module in (
                ("boost", "lightgbm"),
                ("torch", "torch"),
                ("holidays", "holidays"),
                ("tune", "optuna"),
                ("imbalance", "imblearn"),
            )
        },
    }


def start_upload(ws: Workspace, filename: str) -> tuple[str, Path]:
    """A new upload folder for ``filename``: returns (upload id, path to write the file to)."""
    name = _safe_name(filename or "data.csv")
    if Path(name).suffix.lower() not in READERS:
        raise PlainMLError(
            f"Can't read '{name}'.", hint="Upload one of: " + ", ".join(UPLOAD_SUFFIXES)
        )
    upload_id = uuid.uuid4().hex[:12]
    folder = ws.uploads / upload_id
    folder.mkdir(parents=True)
    return upload_id, folder / name


def _upload_error(name: str, exc: PlainMLError) -> PlainMLError:
    """The reader's error, for a browser: the file's own name (never the server's path to it),
    what is wrong in plain words, and what to do next."""
    cause = exc.__cause__
    if (
        isinstance(cause, pd.errors.EmptyDataError)
        or "no columns" in str(exc).lower()
        or "is empty" in str(exc).lower()
    ):
        return PlainMLError(
            f"'{name}' is empty: it has no columns or rows.",
            hint="Check that the sheet was saved with its data, then upload it again.",
        )
    if isinstance(cause, (pd.errors.ParserError, UnicodeDecodeError, ValueError)):
        return PlainMLError(
            f"'{name}' doesn't read as a table.",
            hint="Save it from your spreadsheet app as CSV or Excel, then upload it again.",
        )
    if exc.hint:
        return PlainMLError(exc.message.replace(str(Path(name).resolve()), name), hint=exc.hint)
    return PlainMLError(
        f"Couldn't read '{name}'.",
        hint="Upload a CSV, Excel, Parquet, JSON or TSV file.",
    )


def finish_upload(
    upload_id: str, path: Path, sample: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Read a written upload and remember its summary (removing it if it can't be read)."""
    try:
        summary = {**summarize_upload(path, upload_id), "sample": sample}
    except PlainMLError as exc:
        shutil.rmtree(path.parent, ignore_errors=True)
        raise _upload_error(path.name, exc) from exc
    (path.parent / "upload.json").write_text(
        json.dumps({"file": path.name, **summary}), encoding="utf-8"
    )
    return summary


def sample_upload(ws: Workspace, key: str) -> dict[str, Any]:
    """Start from one of plainml's example datasets, as though it had been uploaded."""
    sample = datasets.get(key)
    upload_id, path = start_upload(ws, sample.file)
    shutil.copyfile(datasets.path(key), path)
    return finish_upload(upload_id, path, sample.to_dict())


def upload_payload(ws: Workspace, upload_id: str) -> dict[str, Any]:
    stored = read_json(ws.upload_path(upload_id).parent / "upload.json")
    stored.pop("file", None)
    return stored


def runs_payload(ws: Workspace) -> list[dict[str, Any]]:
    frame = list_runs(ws.runs)
    if frame.empty:
        return []
    return [{k: _plain(v) for k, v in row.items()} for row in frame.iloc[::-1].to_dict("records")]


def models_payload(ws: Workspace) -> list[dict[str, Any]]:
    return [
        row
        for row in runs_payload(ws)
        if row["kind"] in PREDICTABLE and (ws.runs / row["run"] / MODEL_FILE).is_file()
    ]


def preview_payload(path: Path) -> dict[str, Any]:
    return table_json(pd.read_csv(path, nrows=PREVIEW_ROWS))


def media_type(path: Path) -> str | None:
    return {
        ".md": "text/markdown; charset=utf-8",
        ".yaml": "text/plain; charset=utf-8",
        ".txt": "text/plain; charset=utf-8",
        ".html": "text/html; charset=utf-8",
        ".csv": "text/csv; charset=utf-8",
        ".json": "application/json",
    }.get(path.suffix)


# --- the app -----------------------------------------------------------------------------------


# --- who may call the API ------------------------------------------------------------------

LOOPBACK_NAMES = ("localhost", "127.0.0.1", "::1")
ALL_INTERFACES = ("0.0.0.0", "::", "")
SAFE_METHODS = ("GET", "HEAD", "OPTIONS")


def _host_name(value: str) -> str:
    """The name part of a Host header or URL netloc: 'localhost:8765' -> 'localhost'."""
    value = value.strip().lower().rstrip(".")
    if value.startswith("["):  # [::1]:8765
        return value[1 : value.find("]")] if "]" in value else value[1:]
    if value.count(":") == 1:
        return value.split(":", 1)[0]
    return value  # a bare name, or a bare IPv6 address


def _netloc(value: str) -> str:
    """A Host header or netloc without its default port, for comparing with an Origin."""
    value = value.strip().lower()
    for default in (":80", ":443"):
        if value.endswith(default):
            return value[: -len(default)]
    return value


def allowed_hosts_for(host: str, extra: Iterable[str] = ()) -> set[str] | None:
    """The Host names the server answers to, or None for any (listening on every interface).

    Loopback names always work. A server bound to one address also answers to it. A server
    bound to every interface can't know the names it is reached by, so it accepts any unless
    names are given with --allow-host.
    """
    names = {_host_name(name) for name in extra if name.strip()}
    if host.strip() in ALL_INTERFACES and not names:
        return None
    return (
        names | set(LOOPBACK_NAMES) | ({_host_name(host)} - {_host_name(h) for h in ALL_INTERFACES})
    )


def host_allowed(header: str | None, allowed: set[str] | None) -> bool:
    if allowed is None:
        return True
    if not header:
        return False
    name = _host_name(header)
    return name in allowed or name.endswith(".localhost")


def is_cross_site(headers: Mapping[str, str]) -> bool:
    """Whether a request comes from another website's page, as far as the browser tells us.

    Browsers send Sec-Fetch-Site on every request, and Origin on every POST. Programs (curl,
    Python) send neither, and aren't a cross-site risk. Origin is compared with the Host the
    request was sent to (or the one a proxy forwarded).
    """
    site = (headers.get("sec-fetch-site") or "").lower()
    if site in ("same-origin", "none"):
        return False
    origin = headers.get("origin")
    if origin is None:
        return site in ("cross-site", "same-site")
    if origin.strip().lower() == "null":
        return True
    origin_host = _netloc(urlsplit(origin.strip()).netloc)
    targets = {
        _netloc(value.split(",")[0])
        for value in (headers.get("host"), headers.get("x-forwarded-host"))
        if value
    }
    return origin_host not in targets


def create_app(
    runs_dir: str | Path = DEFAULT_RUNS_DIR,
    *,
    token: str | None = None,
    max_upload_mb: int = 500,
    allowed_hosts: Iterable[str] | None = LOOPBACK_NAMES,
) -> Any:
    """The web app. ``allowed_hosts`` are the Host names it answers to (None: any)."""
    missing = [m for m in ("fastapi", "uvicorn", "multipart") if not is_installed(m)]
    if missing:
        raise PlainMLError(
            "The web app needs a few extra packages.",
            hint='Install them with: pip install "plainml[web]"',
        )
    import fastapi
    from fastapi import File, HTTPException, Request, UploadFile
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles

    ws = Workspace(runs_dir)
    runner = JobRunner()
    token = token if token is not None else os.environ.get("PLAINML_WEB_TOKEN") or None
    app = fastapi.FastAPI(title="plainml", version=__version__, docs_url=None, redoc_url=None)
    app.state.runner = runner
    app.state.workspace = ws

    hosts = None if allowed_hosts is None else {_host_name(h) for h in allowed_hosts}

    @app.middleware("http")
    async def guard(request: Request, call_next: Any) -> Any:
        path = request.url.path
        if not host_allowed(request.headers.get("host"), hosts):
            return JSONResponse(
                {
                    "detail": {
                        "message": "This address isn't one the plainml site answers to.",
                        "hint": "Open it at http://localhost, or start plainml web with --allow-host NAME.",
                    }
                },
                status_code=400,
            )
        if (
            path.startswith("/api/")
            and request.method not in SAFE_METHODS
            and is_cross_site(request.headers)
        ):
            return JSONResponse(
                {"detail": {"message": "Requests from other websites aren't allowed."}},
                status_code=403,
            )
        open_paths = ("/api/info", "/api/login")
        if token and path.startswith("/api/") and path not in open_paths:
            sent = request.cookies.get(COOKIE, "")
            if not secrets.compare_digest(sent.encode(), token.encode()):
                return JSONResponse({"detail": "Sign in first."}, status_code=401)
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        return response

    def fail(exc: PlainMLError, status: int = 422) -> HTTPException:
        return HTTPException(status, {"message": exc.message, "hint": exc.hint})

    @app.get("/api/info")
    def api_info(request: Request) -> dict[str, Any]:
        signed_in = not token or secrets.compare_digest(
            request.cookies.get(COOKIE, "").encode(), token.encode()
        )
        return info_payload(
            ws, needs_token=bool(token), signed_in=signed_in, max_upload_mb=max_upload_mb
        )

    @app.post("/api/login")
    def login(payload: dict[str, Any], request: Request) -> JSONResponse:
        sent = str(payload.get("token", ""))
        if not token or not secrets.compare_digest(sent.encode(), token.encode()):
            raise HTTPException(401, {"message": "That token isn't right."})
        forwarded = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
        secure = request.url.scheme == "https" or forwarded == "https"
        response = JSONResponse({"ok": True})
        response.set_cookie(
            COOKIE, token, httponly=True, samesite="strict", secure=secure, max_age=30 * 86400
        )
        return response

    @app.post("/api/uploads")
    def upload(file: UploadFile = File(...)) -> dict[str, Any]:
        try:
            upload_id, path = start_upload(ws, file.filename or "data.csv")
        except PlainMLError as exc:
            raise fail(exc, 415) from exc
        limit = max_upload_mb * 1024 * 1024
        written = 0
        with path.open("wb") as handle:
            while chunk := file.file.read(1024 * 1024):
                written += len(chunk)
                if written > limit:
                    handle.close()
                    shutil.rmtree(path.parent, ignore_errors=True)
                    raise HTTPException(
                        413,
                        {
                            "message": f"The file is over {max_upload_mb} MB.",
                            "hint": "Start the app with a larger --max-upload-mb, or use the command line.",
                        },
                    )
                handle.write(chunk)
        try:
            return finish_upload(upload_id, path)
        except PlainMLError as exc:
            raise fail(exc) from exc

    @app.get("/api/uploads/{upload_id}")
    def get_upload(upload_id: str) -> dict[str, Any]:
        try:
            return upload_payload(ws, upload_id)
        except PlainMLError as exc:
            raise fail(exc, 404) from exc

    @app.post("/api/samples/{key}")
    def use_sample(key: str) -> dict[str, Any]:
        if key not in datasets.SAMPLES:
            raise HTTPException(404, {"message": f"No example dataset called '{key}'."})
        try:
            return sample_upload(ws, key)
        except PlainMLError as exc:
            raise fail(exc) from exc

    @app.post("/api/jobs")
    def start_job(payload: dict[str, Any]) -> dict[str, Any]:
        task = str(payload.get("task", ""))
        try:
            work = build_work(ws, task, payload.get("upload"), payload.get("options") or {})
        except PlainMLError as exc:
            raise fail(exc) from exc
        job = runner.submit(task, TASK_TITLES.get(task, task), work)
        return job.to_dict()

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str, log_from: int = 0) -> dict[str, Any]:
        job = runner.get(job_id)
        if job is None:
            raise HTTPException(404, {"message": "No such job (the app may have restarted)."})
        return job.to_dict(max(0, log_from))

    def send(path: Path, download: bool) -> FileResponse:
        media = media_type(path) if path.suffix in (".md", ".yaml", ".txt") else None
        if download:
            return FileResponse(
                path, filename=path.name, media_type=media or "application/octet-stream"
            )
        return FileResponse(path, media_type=media)

    @app.get("/api/jobs/{job_id}/files/{relative:path}")
    def job_file(job_id: str, relative: str, download: bool = False) -> FileResponse:
        if runner.get(job_id) is None and not (ws.outputs / job_id).is_dir():
            raise HTTPException(404, {"message": "No such job."})
        try:
            return send(inside(ws.outputs / job_id, relative), download)
        except PlainMLError as exc:
            raise fail(exc, 404) from exc

    @app.get("/api/jobs/{job_id}/preview/{relative:path}")
    def job_preview(job_id: str, relative: str) -> dict[str, Any]:
        try:
            return preview_payload(inside(ws.outputs / job_id, relative))
        except PlainMLError as exc:
            raise fail(exc, 404) from exc

    @app.get("/api/runs")
    def runs() -> list[dict[str, Any]]:
        return runs_payload(ws)

    @app.get("/api/runs/{name}")
    def run(name: str) -> dict[str, Any]:
        try:
            return run_summary(ws, name)
        except PlainMLError as exc:
            raise fail(exc, 404) from exc

    @app.get("/api/runs/{name}/files/{relative:path}")
    def run_file(name: str, relative: str, download: bool = False) -> FileResponse:
        try:
            return send(inside(ws.run_dir(name), relative), download)
        except PlainMLError as exc:
            raise fail(exc, 404) from exc

    @app.get("/api/runs/{name}/preview/{relative:path}")
    def run_preview(name: str, relative: str) -> dict[str, Any]:
        try:
            return preview_payload(inside(ws.run_dir(name), relative))
        except PlainMLError as exc:
            raise fail(exc, 404) from exc

    @app.get("/api/models")
    def models() -> list[dict[str, Any]]:
        return models_payload(ws)

    if (STATIC / "index.html").is_file():
        app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    else:
        from fastapi.responses import HTMLResponse

        @app.get("/", include_in_schema=False)
        def not_built() -> HTMLResponse:
            return HTMLResponse(NOT_BUILT)

    return app


def run_web(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    runs_dir: str | Path = DEFAULT_RUNS_DIR,
    token: str | None = None,
    max_upload_mb: int = 500,
    open_browser: bool = True,
    allow_hosts: Iterable[str] = (),
) -> None:
    uvicorn = require("uvicorn", "The web app")
    allowed = allowed_hosts_for(host, allow_hosts)
    app = create_app(runs_dir, token=token, max_upload_mb=max_upload_mb, allowed_hosts=allowed)
    shown = "localhost" if host in ("127.0.0.1", "0.0.0.0") else host
    url = f"http://{shown}:{port}"
    info(f"plainml web is running at {url}  (Ctrl-C to stop)")
    note(f"Runs are saved in {esc(app.state.workspace.runs)}")
    protected = bool(token or os.environ.get("PLAINML_WEB_TOKEN"))
    if host.strip() in ALL_INTERFACES and not protected:
        note(
            "Listening on all network interfaces with no token: anyone who can reach this "
            "machine can upload data and run jobs. Add --token (or set PLAINML_WEB_TOKEN)."
        )
    if allowed is None:
        note(
            "Answering requests addressed to any name. To accept only your machine's own names, "
            "add them with --allow-host NAME."
        )
    if open_browser:
        import threading
        import webbrowser

        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
