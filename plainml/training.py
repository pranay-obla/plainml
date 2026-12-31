"""Training: try many models with cross-validation, pick the best, explain it and save it.

The flow for ``plainml train``:

1. load the data once and profile it (types, gaps, leakage suspects, imbalance)
2. hold out a test set (stratified for classification) that no model sees during selection
3. cross-validate every candidate model on the rest, including a do-nothing baseline
4. optionally mix the best models into a weighted ensemble (see ensembling.py)
5. evaluate the winner on the held-out test set, measure which columns matter
6. retrain the winner on all the data and save it with a report
"""

from __future__ import annotations

import multiprocessing
import os
import shlex
import shutil
import sys
import time
import warnings
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning, UndefinedMetricWarning
from sklearn.model_selection import (
    StratifiedKFold,
    TunedThresholdClassifierCV,
)
from sklearn.pipeline import Pipeline
from sklearn.utils.parallel import Parallel, delayed

from plainml import __version__
from plainml.card import CARD_FILE, write_model_card
from plainml.console import (
    LIVE_REFRESH,
    console,
    esc,
    fmt_duration,
    fmt_num,
    fmt_pct,
    heading,
    info,
    note,
    quiet,
    warn,
)
from plainml.drift import describe_distribution
from plainml.errors import PlainMLError, did_you_mean, find_column, require
from plainml.evaluation import calibration_verdict, evaluate_model
from plainml.explaining import (
    IMPORTANCE_SECONDS,
    describe_effect,
    feature_effects,
    permutation_table,
    summarize_importance,
    typical_values,
)
from plainml.io import describe_source, fingerprint, load_data, source_stem
from plainml.metrics import Metric, SafeScorer, metrics_for, resolve_metric
from plainml.profiling import (
    Profile,
    build_profile,
    is_imbalanced,
    redact_columns,
    render_profile,
    shown_source,
    split_hints,
)
from plainml.registry import (
    ENSEMBLE_KEY,
    REGISTRY,
    STACKING_KEY,
    BuildOptions,
    ModelSpec,
    build_ensemble,
    build_stacking,
    resolve_keys,
    select_models,
)
from plainml.runs import (
    CONFIG_FILE,
    EVALUATION_FILE,
    HOLDOUT_FILE,
    IMPORTANCE_FILE,
    LEADERBOARD_FILE,
    MODEL_FILE,
    REPORT_FILE,
    RUN_FILE,
    create_run_dir,
    environment,
    write_json,
)
from plainml.schema import Schema, infer_schema
from plainml.splitting import (
    group_labels,
    split_by_group,
    split_by_time,
    split_random,
    time_values,
)
from plainml.tasks import (
    CLASSIFICATION,
    MULTI_REGRESSION,
    MULTILABEL,
    REGRESSION,
    TASK_LABELS,
    TargetInfo,
    normalize_task,
    prepare_target,
    to_python,
)

ProgressCallback = Callable[[float, str], None]

BALANCE_MODES = ("auto", "none", "weights", "smote")
THRESHOLD_MODES = ("auto", "on", "off")
DISPLAY_METRICS = {
    CLASSIFICATION: ["f1", "accuracy", "roc_auc"],
    REGRESSION: ["rmse", "r2", "mae"],
    MULTILABEL: ["f1", "accuracy", "hamming"],
    MULTI_REGRESSION: ["r2", "rmse", "mae"],
}
PARALLEL_CV_THRESHOLD = 50_000  # rows × columns above which CV folds run in parallel
ENSEMBLE_SIZE = 3
BIG_ROWS = 20_000  # above this, check that training fits in memory
FORESTS = ("rf", "extratrees", "bagging")  # their trees grow with the rows, so they can get huge
FOREST_SHARE = 1 / 3  # of the memory allowed for training: the most one forest may take
KEPT_SHARE = 1 / 3  # of that memory: when workers hold more, the next model gets new ones
CHOOSING_SHARE = 0.25  # of the time left after training: the most to spend choosing a mix
GRACE_SECONDS = 5.0  # retraining this quick is always worth going over a time budget for
FINISH_BY = 0.85  # of a time budget: retraining should be done, leaving time to explain and save
SCORE_CELLS = 10_000_000  # rows × classes scored per fold; more only with three or more classes
TRAIN_SCORE_ROWS = 20_000  # training rows scored, to spot overfitting
# models that use every core when trained alone, so retraining is quicker than a fold was
MULTICORE = ("rf", "extratrees", "bagging", "histgb", "xgboost", "lightgbm", "catboost")


@dataclass
class TrainOptions:
    task: str | None = None
    metric: str | None = None
    models: list[str] | None = None
    exclude: list[str] | None = None
    quick: bool = False
    thorough: bool = False
    cv: int = 5
    test_size: float = 0.2
    seed: int = 42
    time_budget: float | None = None
    balance: str = "auto"
    threshold: str = "auto"
    log_target: bool = False
    calibrate: bool = False
    ensemble: bool = True
    refit: bool = True
    save_all: bool = False
    zip: bool = False
    drop: list[str] = field(default_factory=list)
    keep: list[str] = field(default_factory=list)
    sample: float | None = None
    n_jobs: int = -1
    out_dir: str = "runs"
    name: str | None = None
    report: bool = True
    sheet: str | None = None
    query: str | None = None
    table: str | None = None
    engine: str = "auto"
    private: bool = False
    mlflow: bool = False
    group: str | None = None
    time: str | None = None

    @classmethod
    def build(cls, **values: Any) -> TrainOptions:
        known = {f.name for f in fields(cls)}
        unknown = [k for k in values if k not in known]
        if unknown:
            key = unknown[0]
            raise PlainMLError(f"Unknown training option '{key}'.{did_you_mean(key, known)}")
        options = cls(**{k: v for k, v in values.items() if v is not None})
        for name in ("models", "exclude"):
            value = getattr(options, name)
            if isinstance(value, str):
                setattr(options, name, [value])
        for name in ("drop", "keep"):
            value = getattr(options, name)
            if isinstance(value, str):
                value = [value]
            setattr(
                options,
                name,
                [c.strip() for v in value or [] for c in str(v).split(",") if c.strip()],
            )
        options.validate()
        return options

    def validate(self) -> None:
        if not isinstance(self.cv, int) or self.cv < 2:
            raise PlainMLError("--cv must be a whole number of at least 2.")
        if not 0.05 <= float(self.test_size) <= 0.5:
            raise PlainMLError(
                "--test-size must be between 0.05 and 0.5 (the share of rows held out)."
            )
        if self.balance not in BALANCE_MODES:
            raise PlainMLError(
                f"--balance must be one of {', '.join(BALANCE_MODES)}.{did_you_mean(self.balance, BALANCE_MODES)}"
            )
        if self.threshold not in THRESHOLD_MODES:
            raise PlainMLError(f"--threshold must be one of {', '.join(THRESHOLD_MODES)}.")
        if self.n_jobs == 0:
            raise PlainMLError("--n-jobs can't be 0 (use -1 for all cores).")
        if self.group and self.time:
            raise PlainMLError(
                "Use --group or --time, not both.",
                hint="--time suits rows that build up over time; --group suits rows that come in sets "
                "(several per customer, patient or store).",
            )
        resolve_keys(self.models)
        resolve_keys(self.exclude)


@dataclass
class Candidate:
    key: str
    name: str
    template: Any = None
    scores: dict[str, float] = field(default_factory=dict)
    stds: dict[str, float] = field(default_factory=dict)
    train_score: float | None = None
    seconds: float = 0.0
    fit_seconds: float = 0.0  # training on one fold
    cv_jobs: int | None = None  # folds trained at once, if not the run's usual number
    status: str = "ok"  # ok | failed | skipped
    note: str = ""
    baseline: bool = False
    members: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(
        default_factory=dict
    )  # tuned hyperparameters (pipeline param names)
    weights: dict[str, int] = field(default_factory=dict)  # ensemble members' weights
    # predictions on each fold's held-out rows, kept for the weighted ensemble
    fold_predictions: list[Any] | None = field(default=None, repr=False)

    @property
    def spec_key(self) -> str:
        """Registry key, without suffixes like '@default' used to keep leaderboard keys unique."""
        return self.key.split("@")[0]


def _some_of_each(
    y: np.ndarray, rows: np.ndarray, most: int, rng: np.random.Generator
) -> np.ndarray:
    """About ``most`` of ``rows``, with the same share of every class and at least one of each."""
    if len(rows) <= most:
        return rows
    shuffled = pd.Series(y[rows], index=rows).sample(frac=1, random_state=rng)
    place = shuffled.groupby(shuffled.to_numpy()).cumcount()
    size = shuffled.groupby(shuffled.to_numpy()).transform("size")
    return np.sort(shuffled.index[place < np.ceil(size * most / len(rows))].to_numpy())


@dataclass
class Context:
    options: TrainOptions
    data_source: Any
    source: str
    stem: str
    raw_rows: int
    X: pd.DataFrame
    y: Any
    target: TargetInfo
    schema: Schema
    profile: Profile
    metrics: dict[str, Metric]
    metric: Metric
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: Any
    y_test: Any
    cv: Any
    folds: int
    build: BuildOptions
    cv_jobs: int
    balance: str
    smote_k: int
    use_threshold: bool
    data_fingerprint: str
    started: float
    notes: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    split_method: str = "random"
    split_by: str | None = None
    split_description: str = ""
    _splits: list[tuple[np.ndarray, np.ndarray]] = field(default_factory=list, repr=False)
    _width: int | None = field(default=None, repr=False)

    @property
    def task(self) -> str:
        return self.target.task

    @property
    def splits(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """The cross-validation folds, the same for every model."""
        if not self._splits:
            # group and time splits come as a ready-made list of folds
            made = isinstance(self.cv, list)
            self._splits = self.cv if made else list(self.cv.split(self.X_train, self.y_train))
            classes = len(self.target.classes or []) if self.task == CLASSIFICATION else 0
            most = SCORE_CELLS // max(1, classes)
            if classes > 2 and any(len(test) > most for _, test in self._splits):
                # very many classes: scoring every row takes gigabytes, so score the same sample of
                # each fold for every model
                y, rng = np.asarray(self.y_train), np.random.default_rng(self.options.seed)
                self._splits = [(fit, _some_of_each(y, t, most, rng)) for fit, t in self._splits]
        return self._splits

    @property
    def fold_rows(self) -> tuple[float, int]:
        """Rows trained on per fold: the average, and the most (time-ordered folds keep growing)."""
        sizes = [len(train) for train, _ in self.splits]
        return float(np.mean(sizes)), max(sizes)


@dataclass
class TrainResult:
    """What ``plainml.train`` returns: the saved run plus the fitted model."""

    run_dir: Path
    task: str
    target: str | list[str]
    metric: str
    best_model: str
    best_key: str
    cv_score: float
    holdout_scores: dict[str, float]
    leaderboard: pd.DataFrame
    importance: pd.DataFrame
    model: Any
    profile: Profile
    evaluation: dict[str, Any]

    @property
    def model_path(self) -> Path:
        return self.run_dir / MODEL_FILE

    @property
    def report_path(self) -> Path:
        return self.run_dir / REPORT_FILE

    def predict(self, data: Any, **options: Any) -> pd.DataFrame:
        from plainml.predicting import predict

        return predict(self.model, data, **options)

    def __repr__(self) -> str:
        return (
            f"TrainResult(best={self.best_model!r}, {self.metric}={fmt_num(self.cv_score)}, "
            f"run_dir='{self.run_dir}')"
        )

    def _repr_html_(self) -> str:  # pragma: no cover - notebook display
        header = (
            f"<p><b>Best model:</b> {self.best_model} &middot; <b>{self.metric}</b> "
            f"{fmt_num(self.cv_score)} &middot; saved to <code>{self.run_dir}</code></p>"
        )
        return header + self.leaderboard.to_html(index=False, float_format=lambda v: fmt_num(v))


@contextmanager
def _quiet_warnings() -> Iterator[None]:
    """Silence library noise (convergence chatter etc.) during model fitting only."""
    with warnings.catch_warnings():
        for category in (
            ConvergenceWarning,
            UndefinedMetricWarning,
            FutureWarning,
            DeprecationWarning,
            UserWarning,
            RuntimeWarning,
        ):
            warnings.simplefilter("ignore", category)
        yield


def _short_error(exc: BaseException) -> str:
    text = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
    return (text[:140] + "…") if len(text) > 140 else text


def parse_targets(target: Any, columns: Any) -> list[str]:
    if target is None or (isinstance(target, str) and not target.strip()):
        shown = ", ".join(list(map(str, columns))[:15])
        raise PlainMLError(
            "Which column should the model predict?", hint=f"Add --target COLUMN. Columns: {shown}"
        )
    raw = [target] if isinstance(target, str) else list(target)
    names = [part.strip() for item in raw for part in str(item).split(",") if part.strip()]
    resolved = []
    for name in names:
        column = find_column(name, columns, "Target column")
        if column not in resolved:
            resolved.append(column)
    return resolved


def prepare(data: Any, target: Any, options: TrainOptions) -> Context:
    """Load, validate and split the data; decide CV, balancing and parallelism."""
    started = time.time()
    df = load_data(
        data,
        sheet=options.sheet,
        query=options.query,
        table=options.table,
        sample=options.sample,
        engine=options.engine,
        seed=options.seed,
    )
    targets = parse_targets(target, df.columns)
    drop = [find_column(c, df.columns) for c in options.drop]
    keep = [find_column(c, df.columns) for c in options.keep]
    drop = [c for c in drop if c not in targets]
    group = find_column(options.group, df.columns, "Group column") if options.group else None
    time_column = find_column(options.time, df.columns, "Time column") if options.time else None
    for column, flag in ((group, "--group"), (time_column, "--time")):
        if column in targets:
            raise PlainMLError(
                f"'{column}' is the column to predict, so it can't also be used for {flag}."
            )
    # the group identifies who a row is about, not something to learn from (unless --keep)
    if group and group not in keep and group not in drop:
        drop.append(group)
    task = normalize_task(options.task)
    kept, y, tinfo = prepare_target(df, targets, task)
    early_notes: list[str] = []
    times = None
    if time_column:
        times = time_values(kept[time_column], time_column)
        known = times.notna()
        if not known.all():
            missing = int((~known).sum())
            if missing == len(kept):
                raise PlainMLError(f"'{time_column}' is blank in every row.")
            early_notes.append(
                f"Left out {missing:,} row{'s' if missing != 1 else ''} with no '{time_column}': "
                "they can't be put in time order."
            )
            kept, y, times = kept.loc[known], y.loc[known], times.loc[known]
    X = kept.drop(columns=targets)
    schema, infos = infer_schema(X, drop=drop, keep=keep)
    if group and group in schema.dropped and group not in options.drop:
        schema.dropped[group] = "used to keep rows together (--group)"
    source = describe_source(data)
    prof = build_profile(df, schema, infos, source, tinfo, y, X)
    if not (group or time_column):
        prof.issues.extend(split_hints(infos, len(X)))
    if not schema.features:
        reasons = (
            "; ".join(f"{c}: {why}" for c, why in schema.dropped.items())
            or "the target is the only column"
        )
        raise PlainMLError(
            "No usable input columns are left to learn from.",
            hint=f"Not used: {reasons}. Force one in with --keep.",
        )
    if len(X) < 10:
        raise PlainMLError(
            f"Only {len(X)} usable rows; plainml needs at least 10 to train and test a model."
        )

    metrics = metrics_for(tinfo.task, y, n_classes=len(tinfo.classes) if tinfo.classes else None)
    metric = resolve_metric(options.metric, tinfo.task, metrics)
    notes: list[str] = early_notes

    if options.log_target:
        if tinfo.task != REGRESSION:
            raise PlainMLError("--log-target only applies to regression.")
        if float(np.min(y)) < 0:
            raise PlainMLError("--log-target needs a target with no negative values.")

    balance = "none"
    if tinfo.task == CLASSIFICATION:
        if options.balance == "auto":
            # weights lift these scores, but distort probabilities: log loss, ROC AUC and accuracy
            # were worse with them on most of the 23 imbalanced tables tried
            weigh = metric.key in FAIR_TO_RARE_CLASSES and is_imbalanced(y)
            balance = "weights" if weigh else "none"
        else:
            balance = options.balance
        if balance == "smote":
            require("imblearn", "SMOTE balancing")
    elif options.balance in ("weights", "smote"):
        notes.append("--balance only applies to classification; ignored.")

    if group:
        split = split_by_group(
            X,
            y,
            tinfo.task,
            group_labels(kept[group]),
            group,
            options.cv,
            options.test_size,
            options.seed,
        )
    elif time_column and times is not None:
        split = split_by_time(X, y, tinfo.task, times, time_column, options.cv, options.test_size)
    else:
        split = split_random(X, y, tinfo.task, options.cv, options.test_size, options.seed)
    X_train, X_test, y_train, y_test = split.X_train, split.X_test, split.y_train, split.y_test
    cv, folds = split.cv, split.folds
    notes.extend(split.notes)

    smote_k = 5
    if tinfo.task == CLASSIFICATION and split.rarest_in_fold is not None:
        smote_k = min(5, split.rarest_in_fold - 1)
        if balance == "smote" and smote_k < 1:
            balance = "weights"
            notes.append("Too few rare-class rows for SMOTE; using class weights instead.")

    cpus = os.cpu_count() or 1
    size = len(X_train) * max(1, len(schema.features))
    parallel = options.n_jobs != 1 and cpus > 1 and size >= PARALLEL_CV_THRESHOLD
    cv_jobs = min(folds, options.n_jobs if options.n_jobs > 0 else cpus) if parallel else 1
    pos_weight = None
    if tinfo.task == CLASSIFICATION and tinfo.classes and len(tinfo.classes) == 2:
        counts = pd.Series(y_train).value_counts()
        pos_weight = float(
            counts.get(tinfo.classes[0], 1) / max(counts.get(tinfo.classes[1], 1), 1)
        )
    build = BuildOptions(
        seed=options.seed,
        n_jobs=1 if parallel else options.n_jobs,
        class_weight=balance == "weights",
        pos_weight=pos_weight,
        n_rows=len(X_train),
    )
    use_threshold = (
        tinfo.task == CLASSIFICATION
        and tinfo.classes is not None
        and len(tinfo.classes) == 2
        and (
            options.threshold == "on"
            or (
                options.threshold == "auto"
                and balance != "none"
                and metric.key in FAIR_TO_RARE_CLASSES
            )
        )
    )
    if options.threshold == "on" and not use_threshold:
        notes.append("--threshold on only applies to yes/no (binary) classification; ignored.")

    return Context(
        options=options,
        data_source=data,
        source=source,
        stem=source_stem(data),
        raw_rows=len(df),
        X=X,
        y=y,
        target=tinfo,
        schema=schema,
        profile=prof,
        metrics=metrics,
        metric=metric,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        cv=cv,
        folds=folds,
        build=build,
        cv_jobs=cv_jobs,
        balance=balance,
        smote_k=smote_k,
        use_threshold=use_threshold,
        data_fingerprint=fingerprint(kept),
        started=started,
        notes=notes,
        split_method=split.method,
        split_by=split.by,
        split_description=split.description,
    )


def build_estimator(ctx: Context, spec: ModelSpec, build: BuildOptions | None = None) -> Any:
    """Preprocessing + (SMOTE) + model, wrapped for a log-transformed target if asked."""
    from plainml.preprocessing import make_model_pipeline

    estimator = spec.build(ctx.task, build or ctx.build)
    sampler = None
    if ctx.balance == "smote":
        from imblearn.over_sampling import SMOTE

        sampler = SMOTE(k_neighbors=ctx.smote_k, random_state=ctx.options.seed)
    pipeline = make_model_pipeline(ctx.schema, estimator, sampler)
    if ctx.options.log_target:
        return TransformedTargetRegressor(
            regressor=pipeline, func=np.log1p, inverse_func=np.expm1, check_inverse=False
        )
    return pipeline


def _rows(data: Any, index: np.ndarray) -> Any:
    return data.iloc[index] if hasattr(data, "iloc") else np.asarray(data)[index]


def _fit_fold(
    template: Any,
    X: pd.DataFrame,
    y: Any,
    train: np.ndarray,
    test: np.ndarray,
    scoring: dict[str, Any],
    main: str,
    task: str,
    classes: Any,
    keep: bool,
) -> tuple[dict[str, float], float, Any, float, float]:
    """Fit on one fold: held-out scores, training score, predictions (if asked), seconds to fit
    and the most memory this process has used."""
    from plainml.ensembling import fold_predictions
    from plainml.resources import peak_memory

    with _quiet_warnings():
        model = clone(template)
        X_train, y_train = _rows(X, train), _rows(y, train)
        X_test, y_test = _rows(X, test), _rows(y, test)
        start = time.perf_counter()
        model.fit(X_train, y_train)
        seconds = time.perf_counter() - start
        scores = {key: scorer(model, X_test, y_test) for key, scorer in scoring.items()}
        if len(train) > TRAIN_SCORE_ROWS:  # only used to spot overfitting, so a sample will do
            some = np.random.default_rng(0).choice(train, TRAIN_SCORE_ROWS, replace=False)
            X_train, y_train = _rows(X, some), _rows(y, some)
        train_score = scoring[main](model, X_train, y_train)
        predicted = fold_predictions(model, X_test, task, classes) if keep else None
    return scores, train_score, predicted, seconds, peak_memory()


def _summarize_scores(
    ctx: Context, candidate: Candidate, folds: list[dict[str, float]], train: list[float]
) -> None:
    for key, metric in ctx.metrics.items():
        values = np.asarray([fold[key] for fold in folds], dtype=float)
        finite = values[~np.isnan(values)]
        candidate.scores[key] = (
            metric.display(float(finite.mean())) if finite.size else float("nan")
        )
        candidate.stds[key] = float(finite.std()) if finite.size else float("nan")
    trained = np.asarray(train, dtype=float)
    trained = trained[~np.isnan(trained)]
    candidate.train_score = ctx.metric.display(float(trained.mean())) if trained.size else None


def _design_width(ctx: Context) -> int:
    """How many numbers each row becomes once the columns are prepared."""
    if ctx._width is None:
        from plainml.preprocessing import build_preprocessor

        sample = ctx.X_train.sample(min(2000, len(ctx.X_train)), random_state=ctx.options.seed)
        with _quiet_warnings():
            ctx._width = int(build_preprocessor(ctx.schema).fit_transform(sample).shape[1])
    return ctx._width


def fold_jobs(ctx: Context, model_bytes: float = 0.0) -> int:
    """How many folds to train at once without filling the computer's memory."""
    if ctx.cv_jobs == 1 or len(ctx.X_train) < BIG_ROWS:
        return ctx.cv_jobs
    from plainml.resources import WORKER_BYTES, fold_bytes, memory_limit, peak_memory

    rows = ctx.fold_rows[1]
    try:
        width = _design_width(ctx)
    except Exception:  # an odd sample; if the data itself is at fault, training will say so
        return ctx.cv_jobs
    columns = len(ctx.schema.features)
    each = WORKER_BYTES + fold_bytes(rows, columns, width, _n_classes(ctx)) + model_bytes
    # this process, the table and its two parts
    held = max(peak_memory(), WORKER_BYTES + 2 * float(ctx.X.memory_usage(deep=False).sum()))
    return int(min(ctx.cv_jobs, max(1, (memory_limit() - held) // each)))


def _stop_workers(ctx: Context) -> None:
    """Stop the processes that trained the folds. They keep the memory of the models before."""
    if ctx.cv_jobs > 1 and len(ctx.X_train) >= BIG_ROWS:
        from joblib.externals.loky import reusable_executor

        # loky's own function would start a new pool if there's none, which joblib can't use
        pool = getattr(reusable_executor, "_executor", None)
        if pool is not None:
            pool.shutdown(wait=True)


def forest_size(ctx: Context, spec: ModelSpec) -> float:
    """Bytes a random forest would take, judging by how bushy its trees get on a sample."""
    single = ctx.task in (CLASSIFICATION, REGRESSION)
    if spec.key not in FORESTS or len(ctx.X_train) < BIG_ROWS or not single:
        return 0.0
    from plainml.preprocessing import build_preprocessor
    from plainml.resources import forest_bytes

    X = ctx.X_train.sample(2000, random_state=ctx.options.seed)
    model = spec.build(ctx.task, ctx.build)
    trees = model.n_estimators
    with _quiet_warnings():
        model.set_params(n_estimators=2)
        model.fit(build_preprocessor(ctx.schema).fit_transform(X), ctx.y_train.loc[X.index])
    nodes = float(np.mean([tree.tree_.node_count for tree in model.estimators_])) / len(X)
    rows = ctx.fold_rows[1]
    return forest_bytes(trees, nodes * rows, _n_classes(ctx))


FAIR_TO_RARE_CLASSES = ("f1", "balanced_accuracy", "recall", "precision")


class OutOfTime(Exception):
    """A model was stopped because the time budget ran out."""


def _each_fold(
    ctx: Context, parallel: Any, jobs: int, folds: list[Any]
) -> Generator[Any, None, None]:
    """Train the folds ``jobs`` at a time, on large tables never in this process.

    A budget can stop a fold in another process at once, but one in this process only when it ends.
    This process would also keep the memory.
    """
    if jobs == 1 and ctx.cv_jobs > 1 and len(ctx.X_train) >= ESTIMATE_MIN_ROWS:
        parallel.n_jobs = 2  # with 1, joblib trains in this process
        for fold in folds:
            yield from parallel([fold])
            _stop_workers(ctx)  # there's only room for one fold, so not for what the last one left
    else:
        yield from parallel(folds)


def _run_folds(
    ctx: Context, candidate: Candidate, jobs: int, folds: list[Any], done: list[Candidate]
) -> list[Any]:
    """Train the folds, stopping when only enough time is left to retrain the best of ``done``."""
    parallel = Parallel(n_jobs=jobs, return_as="generator", batch_size=1, pre_dispatch=jobs)
    start = time.perf_counter()
    results: list[Any] = []
    running = _each_fold(ctx, parallel, jobs, folds)
    try:
        while len(results) < len(folds):
            if results:
                candidate.fit_seconds = float(np.mean([r[3] for r in results]))
            left = _time_left(ctx, FINISH_BY) - _finish_seconds(ctx, done, candidate)
            if left <= 0:
                raise OutOfTime
            parallel.timeout = left
            results.append(next(running))
    except (OutOfTime, TimeoutError, multiprocessing.TimeoutError):
        candidate.seconds = time.perf_counter() - start
        raise OutOfTime from None
    finally:
        with _quiet_warnings():
            running.close()
    return results


def cross_validate_candidate(
    ctx: Context,
    candidate: Candidate,
    *,
    keep_predictions: bool = False,
    done: list[Candidate] | None = None,
) -> None:
    """Score a model on every fold; with ``keep_predictions``, also keep its fold predictions.

    With a time budget and models already ``done`` (best first), raises OutOfTime when this one
    can't finish in time.
    """
    from plainml.ensembling import fold_classes
    from plainml.resources import memory_limit

    scoring = {key: SafeScorer(metric.scorer()) for key, metric in ctx.metrics.items()}
    keep = keep_predictions and ctx.task in (CLASSIFICATION, REGRESSION)
    classes = fold_classes(ctx.y_train) if keep and ctx.task == CLASSIFICATION else None
    start = time.perf_counter()
    jobs = candidate.cv_jobs or fold_jobs(ctx)
    template = candidate.template
    if candidate.baseline and isinstance(template, Pipeline) and ctx.balance != "smote":
        template = template.steps[-1][1]  # it ignores the columns, so don't prepare them
    folds = [
        delayed(_fit_fold)(
            template,
            ctx.X_train,
            ctx.y_train,
            train,
            test,
            scoring,
            ctx.metric.key,
            ctx.task,
            classes,
            keep,
        )
        for train, test in ctx.splits
    ]
    if done and ctx.options.time_budget:
        results = _run_folds(ctx, candidate, jobs, folds, done)
    else:
        parallel = Parallel(n_jobs=jobs, return_as="generator")
        results = list(_each_fold(ctx, parallel, jobs, folds))
    candidate.seconds = time.perf_counter() - start
    candidate.fit_seconds = float(np.mean([r[3] for r in results]))
    peak = max(r[4] for r in results)
    if not peak or jobs * peak > KEPT_SHARE * memory_limit():
        _stop_workers(ctx)
    _summarize_scores(ctx, candidate, [r[0] for r in results], [r[1] for r in results])
    predictions = [r[2] for r in results]
    if keep and all(p is not None for p in predictions):
        candidate.fold_predictions = predictions


def _overfit_note(candidate: Candidate, metric: Metric) -> str:
    """Flag only big train/validation gaps (tree ensembles always look perfect on training data)."""
    cv_score = candidate.scores.get(metric.key)
    train = candidate.train_score
    if train is None or cv_score is None or np.isnan(cv_score) or candidate.baseline:
        return ""
    if metric.greater_is_better and metric.bounded and train - cv_score > 0.25:
        return f"big train/test gap ({fmt_num(train)} vs {fmt_num(cv_score)})"
    if not metric.greater_is_better and train > 0 and cv_score / train > 4:
        return f"big train/test gap ({fmt_num(train)} vs {fmt_num(cv_score)})"
    return ""


def signal_warning(best: Candidate, baseline: Candidate | None, ctx: Context) -> str | None:
    """Say so when the data barely predicts the target, judged by a metric where 'random' is clear."""
    auc = best.scores.get("roc_auc")
    r2 = best.scores.get("r2")
    if ctx.task == CLASSIFICATION and auc is not None and not np.isnan(auc) and auc < 0.6:
        return (
            f"The best ROC-AUC is {fmt_num(auc)}, close to 0.5 (random guessing): "
            "the columns carry little information about the target."
        )
    if ctx.task == REGRESSION and r2 is not None and not np.isnan(r2) and r2 < 0.05:
        return (
            f"The best R² is {fmt_num(r2)}: the model explains almost none of the variation in "
            f"{ctx.target.display}, so the columns carry little information about it."
        )
    metric = ctx.metric
    if baseline is None or np.isnan(baseline.scores.get(metric.key, float("nan"))):
        return None
    gain = best.scores[metric.key] - baseline.scores[metric.key]
    gain = gain if metric.greater_is_better else -gain
    scale = 1.0 if metric.bounded else max(abs(baseline.scores[metric.key]), 1e-9)
    if gain / scale < 0.02:
        return "No model clearly beats the do-nothing baseline: the columns may not carry information about the target."
    return None


def _score_line(candidate: Candidate, metric: Metric) -> str:
    if candidate.status != "ok":
        style = "error" if candidate.status == "failed" else "muted"
        return f"[{style}]{'✗' if candidate.status == 'failed' else '–'} {candidate.name:<34}[/] [muted]{esc(candidate.note)}[/]"
    score = candidate.scores.get(metric.key, float("nan"))
    spread = candidate.stds.get(metric.key, float("nan"))
    marker = "[muted]·[/]" if candidate.baseline else "[good]✓[/]"
    return (
        f"{marker} {candidate.name:<34} {metric.label} [bold]{fmt_num(score)}[/] "
        f"[muted]± {fmt_spread(spread)}   {fmt_duration(candidate.seconds)}[/]"
    )


def _n_classes(ctx: Context) -> int:
    return len(ctx.target.classes or []) if ctx.task == CLASSIFICATION else 0


def _drop_spare_predictions(ctx: Context, candidates: list[Candidate]) -> None:
    """Keep fold predictions only for the models good enough to be mixed (they add up)."""
    from plainml.ensembling import pool_size

    limit = pool_size(sum(len(test) for _, test in ctx.splits), _n_classes(ctx))
    kept = 0
    for candidate in rank(candidates, ctx.metric):
        if candidate.fold_predictions is None:
            continue
        if candidate.status == "ok" and not candidate.baseline and kept < limit:
            kept += 1
        else:
            candidate.fold_predictions = None


def _time_left(ctx: Context, share: float = 1.0) -> float:
    """Seconds left of the time budget, or of the first ``share`` of it (never below zero)."""
    budget = ctx.options.time_budget
    if not budget:
        return float("inf")
    return max(0.0, share * budget - (time.time() - ctx.started))


def _refit_seconds(ctx: Context, candidate: Candidate) -> float:
    """Roughly how long a model takes to train twice more: for the test set, then on all rows."""
    jobs = candidate.cv_jobs or ctx.cv_jobs
    speedup = min(3, jobs) if candidate.spec_key in MULTICORE else 1
    grown = len(ctx.X_train) / ctx.fold_rows[0]  # a fold leaves some of the training rows out
    return candidate.fit_seconds * grown * (1 + len(ctx.X) / len(ctx.X_train)) / speedup


def _finish_seconds(ctx: Context, done: list[Candidate], candidate: Candidate) -> float:
    """Time to set aside while ``candidate`` trains: enough to retrain it, or the best ones mixed."""
    if ctx.options.ensemble and not ctx.options.quick:
        best = sum(_refit_seconds(ctx, c) for c in done[:ENSEMBLE_SIZE]) / (1 - CHOOSING_SHARE)
    else:
        best = sum(_refit_seconds(ctx, c) for c in done[:1])
    return max(best, _refit_seconds(ctx, candidate))


def weighted_ensemble(ctx: Context, ranked: list[Candidate]) -> Candidate:
    """Mix the best models, weighted by greedy selection on their fold predictions."""
    from plainml.ensembling import blend, fold_classes, pool_size, score_folds, select

    ensemble = Candidate(ENSEMBLE_KEY, "Ensemble (weighted)")
    pool = [c for c in ranked if c.fold_predictions is not None]
    pool = pool[: pool_size(sum(len(test) for _, test in ctx.splits), _n_classes(ctx))]
    if len(pool) < 2:
        ensemble.status, ensemble.note = "skipped", "too few models to mix"
        return ensemble
    start = time.perf_counter()
    classes = fold_classes(ctx.y_train) if ctx.task == CLASSIFICATION else None
    scorers = {key: SafeScorer(metric.scorer()) for key, metric in ctx.metrics.items()}
    truths = [_rows(ctx.y_train, test) for _, test in ctx.splits]
    try:
        with _quiet_warnings():
            refit = {c.key: _refit_seconds(ctx, c) for c in pool}
            left = _time_left(ctx, FINISH_BY)
            members = {
                c.key: c.fold_predictions
                for c in pool
                if c.fold_predictions is not None and refit[c.key] < left
            }
            if len(members) < 2:
                ensemble.status, ensemble.note = "skipped", "no time left to retrain a mix"
                return ensemble
            stop = time.monotonic() + left * CHOOSING_SHARE
            weights = select(members, truths, scorers[ctx.metric.key], ctx.task, classes, stop=stop)
            rushed = time.monotonic() > stop
            while len(weights) > 1 and sum(refit[k] for k in weights) > _time_left(ctx, FINISH_BY):
                # too slow to retrain in the time left: do without the costliest for its weight
                rushed = True
                del members[max(weights, key=lambda k: refit[k] / weights[k])]
                weights = select(
                    members, truths, scorers[ctx.metric.key], ctx.task, classes, stop=stop
                )
            if len(weights) < 2:
                ensemble.status = "skipped"
                ensemble.note = (
                    "no time left to retrain a mix"
                    if rushed
                    else f"no mix beat {pool[0].name} alone"
                )
                return ensemble
            chosen = sorted((c for c in pool if c.key in weights), key=lambda c: -weights[c.key])
            mixed = blend({c.key: members[c.key] for c in chosen}, weights)
            per_metric = {
                key: score_folds(scorer, mixed, truths, ctx.task, classes)
                for key, scorer in scorers.items()
            }
        folds = [{key: values[f] for key, values in per_metric.items()} for f in range(len(mixed))]
        _summarize_scores(ctx, ensemble, folds, [])
        ensemble.template = build_ensemble(
            ctx.task,
            [(c.key, clone(c.template)) for c in chosen],
            [weights[c.key] for c in chosen],
        )
    except Exception as exc:  # the single models still stand
        ensemble.status, ensemble.note = "failed", _short_error(exc)
        return ensemble
    total = sum(weights.values())
    ensemble.name = f"Ensemble (weighted, {len(chosen)} models)"
    ensemble.members = [c.key for c in chosen]
    ensemble.weights = {c.key: weights[c.key] for c in chosen}
    ensemble.note = ", ".join(f"{c.name} {weights[c.key] / total:.0%}" for c in chosen)
    ensemble.seconds = sum(c.seconds for c in chosen) + time.perf_counter() - start
    return ensemble


def run_candidates(
    ctx: Context,
    specs: list[ModelSpec],
    progress_callback: ProgressCallback | None = None,
) -> list[Candidate]:
    """Cross-validate each model (and then an ensemble of the best)."""
    options = ctx.options
    candidates: list[Candidate] = []
    budget = options.time_budget
    use_ensemble = (
        options.ensemble and not options.quick and ctx.task in (CLASSIFICATION, REGRESSION)
    )
    use_stacking = use_ensemble and options.thorough
    total = len(specs) + (1 if use_ensemble else 0) + (1 if use_stacking else 0)
    heading(
        f"Training {len(specs)} models ({ctx.folds}-fold cross-validation on {len(ctx.X_train):,} rows)"
    )
    progress = Progress(
        SpinnerColumn(),
        TextColumn("{task.description}"),
        BarColumn(bar_width=24),
        TextColumn("[muted]{task.completed}/{task.total}[/]"),
        TimeElapsedColumn(),
        console=console,
        auto_refresh=LIVE_REFRESH,
        transient=True,
    )
    stopped = False
    postponed: list[tuple[float, ModelSpec, Candidate]] = []

    if budget and len(ctx.X_train) >= ESTIMATE_MIN_ROWS:
        specs = sorted(specs, key=_turn)

    def finished() -> list[Candidate]:
        """The models trained so far, best first."""
        ranked = rank(candidates, ctx.metric)
        return [
            c
            for c in ranked
            if not c.baseline and np.isfinite(c.scores.get(ctx.metric.key, float("nan")))
        ]

    with progress:
        bar = progress.add_task("Starting", total=total)

        def fit(spec: ModelSpec, candidate: Candidate) -> bool:
            """Cross-validate one model. False if the user stopped it."""
            done = True
            progress.update(bar, description=f"Training {candidate.name}")
            try:
                candidate.template = build_estimator(ctx, spec, _build_for(ctx, candidate))
                cross_validate_candidate(
                    ctx, candidate, keep_predictions=use_ensemble, done=finished()
                )
            except OutOfTime:
                candidate.status = "skipped"
                candidate.note = f"stopped after {fmt_duration(candidate.seconds)}: out of time"
            except KeyboardInterrupt:
                done = False
                candidate.status, candidate.note = "skipped", "stopped by you"
                warn(
                    "Stopping early: finishing with the models trained so far (Ctrl-C again to quit)."
                )
            except Exception as exc:  # one model failing shouldn't sink the run
                candidate.status, candidate.note = "failed", _short_error(exc)
            candidate.note = candidate.note or _overfit_note(candidate, ctx.metric)
            return done

        for i, spec in enumerate(specs):
            name = spec.name(ctx.task)
            candidate = Candidate(spec.key, name, baseline=spec.baseline)
            elapsed = time.time() - ctx.started
            trained_one = any(c.status == "ok" and not c.baseline for c in candidates)
            if stopped or (budget and elapsed > budget and trained_one and not spec.baseline):
                candidate.status = "skipped"
                candidate.note = "stopped by you" if stopped else "time budget reached"
                candidates.append(candidate)
                progress.advance(bar)
                continue
            if not spec.baseline and (budget or len(ctx.X_train) >= BIG_ROWS):
                progress.update(bar, description=f"Sizing up {name}")
                reason, expected = _too_big(ctx, spec, candidate), None
                if budget and not reason:
                    expected = estimate_seconds(ctx, spec, candidate)
                    finish = _finish_seconds(ctx, finished(), candidate)
                    if expected is not None and expected + finish > _time_left(ctx, FINISH_BY):
                        reason = f"would take ~{fmt_duration(expected)}, over the time budget"
                        if not trained_one:
                            postponed.append((expected, spec, candidate))
                if reason:
                    candidate.status, candidate.note = "skipped", reason
                    progress.console.print(_score_line(candidate, ctx.metric))
                    candidates.append(candidate)
                    progress.advance(bar)
                    continue
            if progress_callback:
                progress_callback(i / total, f"Training {name}")
            stopped = not fit(spec, candidate)
            progress.console.print(_score_line(candidate, ctx.metric))
            candidates.append(candidate)
            _drop_spare_predictions(ctx, candidates)
            progress.advance(bar)

        if postponed and not any(c.status == "ok" and not c.baseline for c in candidates):
            # everything looked too slow, but a model is needed: train the quickest anyway
            _, spec, candidate = min(postponed, key=lambda p: p[0])
            candidate.status, candidate.note = "ok", ""
            stopped = not fit(spec, candidate)
            progress.console.print(_score_line(candidate, ctx.metric))

        if use_ensemble and not stopped:
            ranked = [
                c for c in rank(candidates, ctx.metric) if c.status == "ok" and not c.baseline
            ]
            if len(ranked) >= 2:
                members = ranked[:ENSEMBLE_SIZE]
                label = ", ".join(m.name for m in members)
                progress.update(bar, description="Mixing an ensemble")
                if progress_callback:
                    progress_callback(len(specs) / total, "Mixing an ensemble")
                ensemble = weighted_ensemble(ctx, ranked)
                progress.console.print(_score_line(ensemble, ctx.metric))
                candidates.append(ensemble)
                over_budget = budget and time.time() - ctx.started > budget
                if use_stacking and len(members) == ENSEMBLE_SIZE and not over_budget:
                    stack = Candidate(
                        STACKING_KEY,
                        f"Stacked ensemble (top {ENSEMBLE_SIZE} + a combiner)",
                        members=[m.key for m in members],
                        cv_jobs=min(m.cv_jobs or ctx.cv_jobs for m in members),
                    )
                    progress.update(bar, description="Training stacked ensemble")
                    try:
                        stack.template = build_stacking(
                            ctx.task, [(m.key, clone(m.template)) for m in members]
                        )
                        cross_validate_candidate(ctx, stack, done=finished())
                        stack.note = f"{label}"
                    except OutOfTime:
                        stack.status, stack.note = "skipped", "out of time"
                    except KeyboardInterrupt:
                        stack.status, stack.note = "skipped", "stopped by you"
                    except Exception as exc:
                        stack.status, stack.note = "failed", _short_error(exc)
                    progress.console.print(_score_line(stack, ctx.metric))
                    candidates.append(stack)
            progress.advance(bar)
    _stop_workers(ctx)  # the final model needs the memory
    if progress_callback:
        progress_callback(1.0, "Evaluating the best model")
    return candidates


ESTIMATE_MIN_ROWS = 4000


def _too_big(ctx: Context, spec: ModelSpec, candidate: Candidate) -> str:
    """Why a model can't fit in memory ('' if it can). Also sets how many folds to train at once."""
    from plainml.resources import memory_limit

    try:
        size = forest_size(ctx, spec)
    except Exception:  # the estimate failed, so let training try
        size = 0.0
    limit = memory_limit() * FOREST_SHARE
    if size > limit:
        return f"would need ~{size / 1e9:,.0f} GB of memory on this many rows"
    candidate.cv_jobs = fold_jobs(ctx, size)
    return ""


def _build_for(ctx: Context, candidate: Candidate) -> BuildOptions:
    """Build options with more cores per model when fewer folds than usual train at once."""
    jobs = candidate.cv_jobs or ctx.cv_jobs
    if jobs >= ctx.cv_jobs:
        return ctx.build
    cores = ctx.options.n_jobs if ctx.options.n_jobs > 0 else os.cpu_count() or 1
    return replace(ctx.build, n_jobs=max(1, cores // jobs))


# With a time budget, large tables start with the models that usually win there. These train last:
# they rarely beat a boosted model, and could use up its time
BOOSTED = ("histgb", "xgboost", "lightgbm", "catboost")
SLOW_FOR_THEIR_SCORE = ("knn", "svm", "rf", "extratrees", "gbm")


def _turn(spec: ModelSpec) -> int:
    """When a model trains if time is limited: lower goes first."""
    if spec.baseline or spec.key in BOOSTED:
        return 0 if spec.baseline else 1
    return 3 if spec.key in SLOW_FOR_THEIR_SCORE else 2


# The setting for how many trees a model grows. Its training time is proportional to it.
TREES = {"histgb": "max_iter", "catboost": "iterations"}
TRIAL_SHARE = 0.05  # of a model's trees, grown first to see if growing them all is affordable
SIZING_SHARE = 0.03  # of a time budget: the most to spend on a full trial of one model


def _fit_seconds(estimator: Any, X: Any, y: Any) -> float:
    start = time.perf_counter()
    with _quiet_warnings():
        estimator.fit(X, y)
        estimator.predict(X)
    return time.perf_counter() - start


def _trial_seconds(ctx: Context, spec: ModelSpec, estimator: Any, X: Any, y: Any) -> float:
    """How long a model takes to fit a sample. With many classes a boosted model can need minutes
    even for that, so its first few trees are timed before growing them all."""
    name = TREES.get(spec.key, "n_estimators")
    setting, trees = next(
        ((k, v) for k, v in estimator.get_params().items() if k.split("__")[-1] == name and v),
        ("", 0),
    )
    if ctx.options.time_budget and isinstance(trees, int) and trees >= 50:
        few = max(5, round(trees * TRIAL_SHARE))
        scaled = _fit_seconds(clone(estimator).set_params(**{setting: few}), X, y) * trees / few
        if scaled > SIZING_SHARE * ctx.options.time_budget:
            return scaled
    return _fit_seconds(estimator, X, y)


def estimate_seconds(ctx: Context, spec: ModelSpec, candidate: Candidate) -> float | None:
    """Roughly how long cross-validating ``spec`` will take, from a quick fit on a sample.

    Sets ``candidate.fit_seconds``, the estimate for one fold, until it's really measured.
    Only used with --time-budget, so a slow model isn't started when it can't finish in time.
    """
    n_rows = len(ctx.X_train)
    if spec.baseline or n_rows < ESTIMATE_MIN_ROWS:
        return None
    sample = max(500, min(2000, n_rows // 8))
    index = ctx.X_train.sample(sample, random_state=ctx.options.seed).index
    X, y = ctx.X_train.loc[index], ctx.y_train.loc[index]
    try:
        estimator = build_estimator(ctx, spec, _build_for(ctx, candidate))
        seconds = _trial_seconds(ctx, spec, estimator, X, y)
    except Exception:
        return None
    fold_rows = ctx.fold_rows[0]
    per_fold = seconds * (fold_rows / sample) ** spec.cost
    candidate.fit_seconds = per_fold
    # parallel folds share CPU and memory bandwidth, so they speed things up far less than n×
    return per_fold * ctx.folds / max(1, candidate.cv_jobs or ctx.cv_jobs) ** 0.5 * 1.2


def rank(candidates: list[Candidate], metric: Metric) -> list[Candidate]:
    def usable(c: Candidate) -> bool:
        return c.status == "ok" and not np.isnan(c.scores.get(metric.key, float("nan")))

    sign = -1.0 if metric.greater_is_better else 1.0
    # ties go to the steadier model, then the faster one
    ok = sorted(
        (c for c in candidates if usable(c)),
        key=lambda c: (sign * c.scores[metric.key], c.stds.get(metric.key, 0.0), c.seconds),
    )
    return ok + [c for c in candidates if not usable(c)]


def pick_best(ranked: list[Candidate], metric: Metric) -> Candidate:
    for candidate in ranked:
        if (
            candidate.status == "ok"
            and not candidate.baseline
            and not np.isnan(candidate.scores.get(metric.key, float("nan")))
        ):
            return candidate
    failures = [c for c in ranked if c.status == "failed"]
    failures += [c for c in ranked if c.status == "skipped" and c.note]
    detail = f" {failures[0].name}: {failures[0].note}." if failures else ""
    raise PlainMLError(f"No model could be trained.{detail}", hint="Run with --debug for details.")


def leaderboard_frame(ranked: list[Candidate], ctx: Context) -> pd.DataFrame:
    rows = []
    position = 0
    for candidate in ranked:
        if candidate.status == "ok":
            position += 1
        row: dict[str, Any] = {
            "rank": position if candidate.status == "ok" else None,
            "model": candidate.name,
            "key": candidate.key,
        }
        for key in ctx.metrics:
            row[key] = candidate.scores.get(key)
        row[f"{ctx.metric.key}_std"] = candidate.stds.get(ctx.metric.key)
        row[f"train_{ctx.metric.key}"] = candidate.train_score
        row["seconds"] = round(candidate.seconds, 2)
        row["status"] = candidate.status
        row["note"] = candidate.note
        rows.append(row)
    return pd.DataFrame(rows)


def fmt_spread(value: float | None) -> str:
    """A standard deviation to two significant digits: it has no more precision than that."""
    if value is None or not np.isfinite(value):
        return "—"
    if value == 0:
        return "0"
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:.2g}"


def render_leaderboard(frame: pd.DataFrame, ctx: Context, best_key: str) -> None:
    heading("Leaderboard")
    shown = [ctx.metric.key] + [
        k for k in DISPLAY_METRICS[ctx.task] if k != ctx.metric.key and k in ctx.metrics
    ]
    labels = [
        ctx.metrics[k].label + (" ↑" if ctx.metrics[k].greater_is_better else " ↓") for k in shown
    ]
    rows: list[dict[str, Any]] = []
    for _, row in frame.iterrows():
        is_best = row["key"] == best_key
        cells = [fmt_num(row[key]) for key in shown]
        if row["status"] == "ok":
            cells[0] += f" ±{fmt_spread(row[f'{ctx.metric.key}_std'])}"
        rows.append(
            {
                "rank": "" if pd.isna(row["rank"]) else str(int(row["rank"])),
                "model": f"★ {row['model']}" if is_best else str(row["model"]),
                "cells": cells,
                "time": fmt_duration(row["seconds"]) if row["status"] == "ok" else "",
                "note": str(row["note"] or ""),
                "style": "best"
                if is_best
                else ("muted" if row["key"] == "baseline" or row["status"] != "ok" else ""),
            }
        )
    # Lay the table out by hand: scores and times always get their full width, model
    # names shrink if they must, and notes use whatever is left (or are hidden).
    gap = 2
    score_widths = [
        max(len(label), *(len(r["cells"][i]) for r in rows)) for i, label in enumerate(labels)
    ]
    fixed = 2 + sum(score_widths) + max(4, *(len(r["time"]) for r in rows))
    model_width = max(len("Model"), *(len(r["model"]) for r in rows))
    columns_count = 3 + len(labels)
    available = console.width - fixed - gap * columns_count
    model_width = max(14, min(model_width, 36, available))
    notes_width = available - model_width - gap
    show_notes = notes_width >= 12 and any(r["note"] for r in rows)

    table = Table(
        header_style="muted", box=None, pad_edge=False, show_edge=False, collapse_padding=True
    )
    table.add_column("#", justify="right", style="muted", no_wrap=True, width=2)
    table.add_column("Model", no_wrap=True, overflow="ellipsis", width=model_width)
    for i, (label, width) in enumerate(zip(labels, score_widths, strict=True)):
        table.add_column(
            label, justify="right", style="bold" if i == 0 else "", no_wrap=True, width=width
        )
    table.add_column("Time", justify="right", style="muted", no_wrap=True)
    if show_notes:
        table.add_column(
            "Notes", style="muted", overflow="ellipsis", no_wrap=True, width=min(notes_width, 48)
        )
    for r in rows:
        cells = [r["rank"], esc(r["model"]), *r["cells"], r["time"]]
        if show_notes:
            cells.append(esc(r["note"]))
        table.add_row(*cells, style=r["style"])
    console.print(table)
    direction = "higher" if ctx.metric.greater_is_better else "lower"
    note(
        f"Ranked by {ctx.metric.label} ({direction} is better): {esc(ctx.metric.describe(ctx.target.display))}"
    )
    if not show_notes and any(r["note"] for r in rows):
        note("Widen the terminal to see notes, or open leaderboard.csv / report.html.")


def command_line() -> str:
    program = Path(sys.argv[0]).name if sys.argv else ""
    if program in ("plainml", "plainml.exe", "__main__.py"):
        return "plainml " + shlex.join(sys.argv[1:])
    return "Python API"


def _example_row(X: pd.DataFrame, features: list[str]) -> dict[str, Any]:
    if X.empty:
        return {}
    row = X[features].iloc[0]
    return {
        k: (
            None
            if pd.isna(v)
            else to_python(v)
            if not isinstance(v, pd.Timestamp)
            else v.isoformat()
        )
        for k, v in row.items()
    }


def _final_template(ctx: Context, best: Candidate) -> Any:
    build = replace(ctx.build, n_jobs=ctx.options.n_jobs)
    if best.spec_key in REGISTRY:
        template = build_estimator(ctx, REGISTRY[best.spec_key], build)
        if best.params:
            template.set_params(**best.params)
    else:
        # the members were set up to share the cores between folds; now each has them all
        template = clone(best.template)
        cores = {
            key: ctx.options.n_jobs if key.endswith("n_jobs") or ctx.options.n_jobs > 0 else -1
            for key, value in template.get_params().items()
            if "model__" in key and key.endswith(("n_jobs", "thread_count")) and value is not None
        }
        template.set_params(**cores)
    if ctx.options.calibrate and ctx.task == CLASSIFICATION:
        # isotonic needs plenty of rows; Platt scaling (sigmoid) is safer on small data
        template = CalibratedClassifierCV(
            template,
            method="isotonic" if len(ctx.X_train) >= 1000 else "sigmoid",
            cv=StratifiedKFold(
                n_splits=min(5, ctx.folds), shuffle=True, random_state=ctx.options.seed
            ),
            ensemble=False,
        )
    if ctx.use_threshold:
        template = TunedThresholdClassifierCV(
            template,
            scoring=ctx.metric.scorer(),
            cv=StratifiedKFold(
                n_splits=min(5, ctx.folds), shuffle=True, random_state=ctx.options.seed
            ),
            random_state=ctx.options.seed,
        )
    return template


def _config_for(ctx: Context) -> dict[str, Any]:
    defaults = asdict(TrainOptions())
    config: dict[str, Any] = {
        "data": shown_source(ctx.source, ctx.options.private)
        if not isinstance(ctx.data_source, pd.DataFrame)
        else None,
        "target": ctx.target.names[0] if len(ctx.target.names) == 1 else ctx.target.names,
    }
    for key, value in asdict(ctx.options).items():
        if value != defaults.get(key) and key not in ("out_dir", "name"):
            config[key] = value
    config["task"] = ctx.task
    return {k: v for k, v in config.items() if v is not None}


def finalize(
    ctx: Context,
    candidates: list[Candidate],
    *,
    kind: str = "train",
    extra: dict[str, Any] | None = None,
    progress_callback: ProgressCallback | None = None,
) -> TrainResult:
    """Evaluate the winner on the test set, explain it, retrain on everything, save."""
    options = ctx.options
    metric = ctx.metric
    ranked = rank(candidates, metric)
    best = pick_best(ranked, metric)
    leaderboard = leaderboard_frame(ranked, ctx)
    render_leaderboard(leaderboard, ctx, best.key)

    with (
        console.status(f"Testing {best.name} on {len(ctx.X_test):,} held-out rows…"),
        _quiet_warnings(),
    ):
        template = _final_template(ctx, best)
        start = time.perf_counter()
        fitted = clone(template).fit(ctx.X_train, ctx.y_train)
        refit = (time.perf_counter() - start) * len(ctx.X) / len(ctx.X_train)
        evaluation, rows = evaluate_model(
            fitted,
            ctx.X_test,
            ctx.y_test,
            ctx.task,
            ctx.metrics,
            label_maps=ctx.target.label_maps,
            seed=options.seed,
        )
    features = ctx.schema.features
    with console.status("Measuring which columns matter…"), _quiet_warnings():
        importance = permutation_table(
            fitted,
            ctx.X_test[features],
            ctx.y_test,
            metric,
            seed=options.seed,
            # with a time budget, leave enough of it to retrain and save the model
            seconds=min(IMPORTANCE_SECONDS, max(5.0, 0.7 * (_time_left(ctx) - refit))),
        )
        top = importance["feature"].head(6).tolist()
        effects = feature_effects(
            fitted,
            ctx.X_test[features],
            ctx.schema,
            top,
            ctx.task,
            ctx.target.classes,
            seed=options.seed,
        )
    sentences = summarize_importance(importance) + [
        describe_effect(e, ctx.target.display, ctx.task) for e in effects
    ]
    evaluation["effects"] = effects
    evaluation["sentences"] = sentences

    refit_rows = len(ctx.X)
    in_time = refit <= max(_time_left(ctx), GRACE_SECONDS)
    if options.refit and not in_time:
        ctx.notes.append(
            f"No time was left to retrain {best.name} on all rows, so the saved model has "
            "learned from the training rows only."
        )
    if options.refit and in_time:
        fitted = None  # a big forest can take gigabytes, so don't hold two of them
        if progress_callback:
            progress_callback(1.0, f"Retraining {best.name} on all rows")
        with (
            console.status(f"Retraining {best.name} on all {len(ctx.X):,} rows…"),
            _quiet_warnings(),
        ):
            final = clone(template).fit(ctx.X, ctx.y)
    else:
        final, refit_rows = fitted, len(ctx.X_train)

    run_dir = create_run_dir(options.out_dir, options.name or ctx.stem)
    created = datetime.now().isoformat(timespec="seconds")
    meta = {
        "plainml_version": __version__,
        "packages": environment()["packages"],
        "created": created,
        "run": run_dir.name,
        "task": ctx.task,
        "targets": ctx.target.names,
        "features": features,
        "schema": ctx.schema.to_dict(),
        "classes": ctx.target.classes,
        "label_maps": ctx.target.label_maps,
        "metric": metric.key,
        "model": best.name,
        "model_key": best.key,
        "cv_score": best.scores.get(metric.key),
        "holdout_scores": evaluation["scores"],
        "threshold": evaluation.get("threshold"),
        "log_target": options.log_target,
        "typical": typical_values(ctx.X, ctx.schema),
        "drift_profile": describe_distribution(ctx.X, ctx.schema),
        "importance": {str(r.feature): float(r.share) for r in importance.itertuples()},
        "example": {} if options.private else _example_row(ctx.X_test, features),
        "private": options.private,
    }
    final.plainml_meta_ = meta
    joblib.dump(final, run_dir / MODEL_FILE, compress=3)

    if options.save_all:
        models_dir = run_dir / "models"
        models_dir.mkdir()
        with console.status("Saving every model…"), _quiet_warnings():
            for candidate in ranked:
                if candidate.status != "ok" or candidate.baseline or candidate.template is None:
                    continue
                model = clone(candidate.template).fit(ctx.X, ctx.y)
                model.plainml_meta_ = {
                    **meta,
                    "model": candidate.name,
                    "model_key": candidate.key,
                    "cv_score": candidate.scores.get(metric.key),
                }
                joblib.dump(model, models_dir / f"{candidate.key}.joblib", compress=3)

    if options.private:  # keep the scores, not copies of the input rows
        holdout = rows.reset_index(drop=True).rename_axis("row").reset_index()
    else:
        holdout = pd.concat([ctx.X_test, rows], axis=1)
    holdout.to_csv(run_dir / HOLDOUT_FILE, index=False)
    leaderboard.to_csv(run_dir / LEADERBOARD_FILE, index=False)
    importance.to_csv(run_dir / IMPORTANCE_FILE, index=False)
    write_json(run_dir / EVALUATION_FILE, evaluation)

    baseline = next((c for c in ranked if c.baseline and c.status == "ok"), None)
    info_json = {
        "kind": kind,
        "plainml_version": __version__,
        "created": created,
        "command": "(hidden: private run)" if options.private else command_line(),
        "task": ctx.task,
        "task_label": TASK_LABELS[ctx.task],
        "task_reason": ctx.target.reason,
        "target": ctx.target.name,
        "metric": metric.key,
        "metric_label": metric.label,
        "metric_explain": metric.describe(ctx.target.display),
        "metric_greater_is_better": metric.greater_is_better,
        "data": {
            "source": shown_source(ctx.source, options.private),
            "rows": len(ctx.X),
            "raw_rows": ctx.raw_rows,
            "columns": len(ctx.schema.order) + len(ctx.target.names),
            "fingerprint": ctx.data_fingerprint,
        },
        "options": asdict(options),
        "schema": ctx.schema.to_dict(),
        "profile": {
            "issues": [asdict(i) for i in ctx.profile.issues],
            "target": ctx.profile.target,
            "columns": redact_columns([c.to_dict() for c in ctx.profile.columns])
            if options.private
            else [c.to_dict() for c in ctx.profile.columns],
            "n_duplicates": ctx.profile.n_duplicates,
        },
        "classes": ctx.target.classes,
        "label_maps": ctx.target.label_maps,
        "split": {
            "train_rows": len(ctx.X_train),
            "test_rows": len(ctx.X_test),
            "cv_folds": ctx.folds,
            "stratified": ctx.split_method == "stratified"
            or (ctx.split_method == "group" and ctx.task == CLASSIFICATION),
            "method": ctx.split_method,
            "by": ctx.split_by,
            "description": ctx.split_description,
        },
        "balance": ctx.balance,
        "threshold": evaluation.get("threshold"),
        "best": {
            "key": best.key,
            "name": best.name,
            "cv_score": best.scores.get(metric.key),
            "cv_std": best.stds.get(metric.key),
            "train_score": best.train_score,
            "holdout": evaluation["scores"],
            "refit_rows": refit_rows,
            "members": best.members,
            "weights": best.weights,
            "params": {k.split("__")[-1]: v for k, v in best.params.items()},
        },
        "baseline": {"cv_score": baseline.scores.get(metric.key)} if baseline else None,
        "skipped": ctx.skipped,
        "notes": ctx.notes,
        "timings": {"total_seconds": round(time.time() - ctx.started, 2)},
        "environment": environment(),
        "files": {
            "model": MODEL_FILE,
            "report": REPORT_FILE if options.report else None,
            "leaderboard": LEADERBOARD_FILE,
            "evaluation": EVALUATION_FILE,
            "importance": IMPORTANCE_FILE,
            "holdout_predictions": HOLDOUT_FILE,
            "config": CONFIG_FILE,
            "model_card": CARD_FILE,
        },
        **(extra or {}),
    }
    write_json(run_dir / RUN_FILE, info_json)
    try:
        write_model_card(run_dir)
    except Exception as exc:
        warn(f"Couldn't write the model card: {esc(_short_error(exc))}")
    (run_dir / CONFIG_FILE).write_text(
        "# Rerun with: plainml train --config "
        + str(run_dir / CONFIG_FILE)
        + "\n"
        + yaml.safe_dump(_config_for(ctx), sort_keys=False),
        encoding="utf-8",
    )
    if options.report:
        try:
            from plainml.report import write_report

            write_report(run_dir)
        except Exception as exc:  # the model is saved; a report bug shouldn't lose it
            warn(f"Couldn't write the HTML report: {esc(_short_error(exc))}")
    if options.mlflow:
        try:
            from plainml.tracking import log_run

            log_run(run_dir)
        except PlainMLError:
            raise
        except Exception as exc:  # the run is saved; a tracking-server hiccup shouldn't lose it
            warn(f"Couldn't log to MLflow: {esc(_short_error(exc))}")
    archive = None
    if options.zip:
        archive = Path(shutil.make_archive(str(run_dir), "zip", root_dir=run_dir))

    result = TrainResult(
        run_dir=run_dir,
        task=ctx.task,
        target=ctx.target.name,
        metric=metric.key,
        best_model=best.name,
        best_key=best.key,
        cv_score=best.scores.get(metric.key, float("nan")),
        holdout_scores=evaluation["scores"],
        leaderboard=leaderboard,
        importance=importance,
        model=final,
        profile=ctx.profile,
        evaluation=evaluation,
    )
    render_summary(result, ctx, best, baseline, archive)
    return result


def render_summary(
    result: TrainResult,
    ctx: Context,
    best: Candidate,
    baseline: Candidate | None,
    archive: Path | None,
) -> None:
    metric = ctx.metric
    heading("Result")
    console.print(f"[best]★ Best model: {best.name}[/]")
    spread = best.stds.get(metric.key)
    line = f"  {metric.label} [bold]{fmt_num(best.scores.get(metric.key))}[/] ± {fmt_spread(spread)} in {ctx.folds}-fold cross-validation"
    if baseline:
        line += f" [muted](baseline {fmt_num(baseline.scores.get(metric.key))})[/]"
    console.print(line)
    shown = [metric.key] + [k for k in DISPLAY_METRICS[ctx.task] if k != metric.key]
    held = " · ".join(
        f"{ctx.metrics[k].label} {fmt_num(result.holdout_scores.get(k))}"
        for k in shown
        if k in result.holdout_scores
    )
    console.print(f"  On {len(ctx.X_test):,} held-out test rows: {held}")
    if ctx.split_method in ("group", "time"):
        console.print(f"  [muted]{esc(ctx.split_description)}[/]", soft_wrap=True)
    console.print(
        f"  [muted]{metric.label}: {esc(metric.describe(ctx.target.display))}[/]", soft_wrap=True
    )
    threshold = result.evaluation.get("threshold")
    if threshold is not None:
        console.print(
            f"  [muted]Decision threshold tuned to {threshold:.2f} (instead of 0.5) to maximise {metric.label}.[/]"
        )
    calibration = result.evaluation.get("calibration")
    if calibration:
        verdict = calibration_verdict(calibration["ece"])
        line = f"  [muted]Probabilities are {verdict} (off by {fmt_pct(calibration['ece'], 1)} on average)"
        if calibration["ece"] > 0.08 and not ctx.options.calibrate:
            line += "; retrain with --calibrate if you rely on them"
        console.print(line + ".[/]")

    problem = signal_warning(best, baseline, ctx)
    if problem:
        warn(esc(problem))
    if best.note.startswith("big train/test gap"):
        warn(
            f"{best.name} does much better on its training data than on new data ({best.note[len('big train/test gap ') :]}); it may be memorising rather than learning."
        )
    for message in ctx.notes:
        info(esc(message))
    if result.evaluation.get("sentences"):
        heading("What drives the predictions")
        for sentence in result.evaluation["sentences"][:5]:
            console.print(f"• {esc(sentence)}")

    heading("Saved")
    run_dir = result.run_dir
    console.print(f"[bold]{esc(run_dir)}[/]")
    console.print(
        f"  {MODEL_FILE:<24}[muted]the trained model, retrained on all {len(ctx.X):,} rows[/]"
    )
    if ctx.options.report:
        console.print(f"  {REPORT_FILE:<24}[muted]charts and explanations; open it in a browser[/]")
    console.print(f"  {LEADERBOARD_FILE:<24}[muted]every model's scores[/]")
    console.print(f"  {HOLDOUT_FILE:<24}[muted]test rows with actual vs predicted values[/]")
    if (run_dir / CARD_FILE).is_file():
        console.print(f"  {CARD_FILE:<24}[muted]a one-page summary to share with the model[/]")
    if archive:
        console.print(f"  [muted]Zipped to {esc(archive)}[/]")
    console.print()
    console.print("[muted]Next:[/]")
    console.print("  plainml predict latest NEW_DATA.csv -o predictions.csv")
    console.print("  plainml explain latest")
    if best.spec_key in REGISTRY and REGISTRY[best.spec_key].space(ctx.task) and not best.params:
        console.print("  plainml tune latest")


def train(
    data: Any = None,
    target: Any = None,
    *,
    config: str | Path | None = None,
    verbose: bool = True,
    progress: ProgressCallback | None = None,
    **options: Any,
) -> TrainResult:
    """Train and compare models, then save the best one with a report.

    ``data`` is a file path, URL, SQL URL or DataFrame; ``target`` the column(s) to predict.
    Every CLI option is available as a keyword, e.g. ``quick=True``, ``metric="roc_auc"``,
    ``models=["rf", "xgboost"]``, ``time_budget=300``. ``config`` loads a YAML file of options.
    """
    if config:
        from plainml.config import load_config

        loaded = load_config(config)
        data = data if data is not None else loaded.pop("data", None)
        target = target if target is not None else loaded.pop("target", None)
        loaded.pop("data", None)
        loaded.pop("target", None)
        options = {**loaded, **options}
    if data is None:
        raise PlainMLError("No data given.", hint="Pass a file path, URL or DataFrame.")
    if "time_budget" in options:
        from plainml.console import parse_duration

        options["time_budget"] = parse_duration(options["time_budget"])
    opts = TrainOptions.build(**options)

    with quiet(not verbose):
        ctx = prepare(data, target, opts)
        render_profile(ctx.profile, columns=False)
        if ctx.balance != "none":
            info(
                f"Balancing classes with {'class weights' if ctx.balance == 'weights' else 'SMOTE oversampling'}."
            )
        selection = select_models(
            ctx.task,
            include=opts.models,
            exclude=opts.exclude,
            quick=opts.quick,
            thorough=opts.thorough,
            n_rows=len(ctx.X_train),
            y=ctx.y_train if ctx.task in (REGRESSION, MULTI_REGRESSION) else None,
        )
        ctx.skipped = selection.skipped
        for key, reason in selection.skipped.items():
            note(f"Skipping {key}: {esc(reason)}")
        if not [s for s in selection.specs if not s.baseline]:
            raise PlainMLError(
                "No models left to train.",
                hint="Check --models / --exclude, or run: plainml models",
            )
        candidates = run_candidates(ctx, selection.specs, progress)
        return finalize(ctx, candidates, progress_callback=progress)
