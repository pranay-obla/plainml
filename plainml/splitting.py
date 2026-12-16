"""How training rows are divided: the held-out test set, and the cross-validation folds.

Three ways, chosen by ``plainml train``'s options:

- **at random** (the default), keeping class proportions for classification
- **by group** (``--group COLUMN``): rows that share a value (a customer, a patient, a store)
  always land on the same side, so the test and every validation fold hold only groups the
  model never saw. Without it, a model can score well by recognising people it has met.
- **by time** (``--time COLUMN``): the test rows are the latest ones, and every validation fold
  trains on earlier rows and scores later ones, the way the model will be used.

Group and time splits give cross-validation as a list of (train, test) index pairs, so every
caller (training, tuning) can pass it to scikit-learn unchanged.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from pandas.api import types as ptypes
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)

from plainml.console import fmt_num, fmt_pct
from plainml.errors import PlainMLError
from plainml.preprocessing import category_strings
from plainml.schema import coerce_numeric, guess_date_format, parse_dates
from plainml.tasks import CLASSIFICATION

RANDOM = "random"
STRATIFIED = "stratified"
GROUP = "group"
TIME = "time"

MIN_GROUPS = 4  # a test set and at least two validation folds of unseen groups
MIN_TIME_TRAIN_ROWS = 10
MIN_VALIDATION_ROWS = 2  # per time-ordered validation fold
BLANK_GROUP = "(blank)"

Folds = list[tuple[np.ndarray, np.ndarray]]


@dataclass
class Split:
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: Any
    y_test: Any
    cv: Any  # a scikit-learn splitter, or a list of (train, test) index pairs
    folds: int
    method: str
    description: str
    by: str | None = None
    rarest_in_fold: int | None = None  # classification: the rarest class's rows in a training fold
    notes: list[str] = field(default_factory=list)


def group_labels(series: pd.Series) -> pd.Series:
    """One label per row; blanks form a group of their own."""
    labels = category_strings(series)
    return labels.where(labels.notna(), BLANK_GROUP).astype(str)


def time_values(series: pd.Series, column: str) -> pd.Series:
    """The column as sortable values: datetimes, or numbers (years, timestamps, period counters)."""
    if ptypes.is_bool_dtype(series):
        raise PlainMLError(f"'{column}' holds yes/no values, not dates or times.")
    if ptypes.is_numeric_dtype(series):
        return series.astype(float)
    if ptypes.is_datetime64_any_dtype(series):
        return parse_dates(series)
    present = int(series.notna().sum())
    # numbers first: date parsing would read "1,200" as the year 1200
    numbers = coerce_numeric(series)
    if present and numbers.notna().sum() >= 0.9 * present:
        return numbers
    dates = parse_dates(series, guess_date_format(series))
    if present and dates.notna().sum() >= 0.9 * present:
        return dates
    raise PlainMLError(
        f"'{column}' doesn't hold dates or numbers, so rows can't be put in time order.",
        hint="Pick a column of dates (or years, or a running period number) for --time.",
    )


def _show_time(value: Any) -> str:
    if isinstance(value, pd.Timestamp):
        if value == value.normalize():
            return value.strftime("%Y-%m-%d")
        return value.isoformat(sep=" ", timespec="minutes")
    return fmt_num(float(value))


def _classes_per_fold(splits: Folds, y_train: Any) -> list[int]:
    labels = pd.Series(np.asarray(y_train))
    return [int(labels.iloc[train].nunique()) for train, _ in splits]


def _rarest(splits: Folds, y_train: Any) -> int:
    labels = pd.Series(np.asarray(y_train))
    return min(int(labels.iloc[train].value_counts().min()) for train, _ in splits)


def _fit_folds(
    make: Callable[[int], Folds], most: int, y_train: Any, task: str
) -> tuple[Folds, int, bool]:
    """The most folds (≤ ``most``) whose training parts hold every class.

    Falls back to the most folds whose training parts hold at least two classes; the last
    value says whether that fallback was needed. Regression takes ``most`` as it is.
    """
    if task != CLASSIFICATION:
        return make(most), most, False
    n_classes = int(pd.Series(np.asarray(y_train)).nunique())
    usable: tuple[Folds, int] | None = None
    for k in range(most, 1, -1):
        splits = make(k)
        counts = _classes_per_fold(splits, y_train)
        if min(counts) == n_classes:
            return splits, k, False
        if usable is None and min(counts) >= 2:
            usable = (splits, k)
    if usable is None:
        raise PlainMLError(
            "Every way of ordering the folds leaves a training part with only one class.",
            hint="The classes are bunched together in time or in a few groups; drop --group / --time, or use more data.",
        )
    return usable[0], usable[1], True


def _rows_until(labels: np.ndarray | None, wanted: int | None) -> int:
    """How many leading rows it takes to see ``wanted`` classes (all of them if None)."""
    if labels is None:
        return 1
    goal = len(set(labels)) if wanted is None else wanted
    seen: set[Any] = set()
    for i, value in enumerate(labels):
        seen.add(value)
        if len(seen) >= goal:
            return i + 1
    return len(labels) + 1


def _time_folds(n_train: int, most: int, first: int) -> tuple[int, int | None, int] | None:
    """(folds, validation size or None for the default, rows before validation starts, or 0).

    Uses as many folds as possible (up to ``most``) whose first training part has at least
    ``first`` rows, shrinking the validation parts before giving up folds.
    """
    for folds in range(most, 1, -1):
        size = n_train // (folds + 1)
        if size >= 1 and n_train - folds * size >= first:
            return folds, None, 0
        size = (n_train - first) // folds
        if size >= MIN_VALIDATION_ROWS:
            return folds, size, n_train - folds * size
    return None


def split_random(X: pd.DataFrame, y: Any, task: str, cv: int, test_size: float, seed: int) -> Split:
    """The default: a random test set (stratified for classification) and shuffled k-fold CV."""
    notes: list[str] = []
    method = STRATIFIED if task == CLASSIFICATION else RANDOM
    stratify = y if task == CLASSIFICATION else None
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=stratify
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed
        )
        method = RANDOM
        notes.append("The test split couldn't keep class proportions (too few rows per class).")

    folds = cv
    rarest = None
    splitter: Any
    if task == CLASSIFICATION:
        smallest = int(pd.Series(y_train).value_counts().min())
        if smallest < folds:
            folds = max(2, smallest)
            notes.append(
                f"Using {folds}-fold cross-validation: the rarest class has only {smallest} training rows."
            )
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        rarest = int(smallest * (folds - 1) / folds)
    else:
        folds = min(folds, len(X_train))
        splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
    description = "The test rows were picked at random" + (
        ", keeping the share of each class." if method == STRATIFIED else "."
    )
    return Split(
        X_train,
        X_test,
        y_train,
        y_test,
        cv=splitter,
        folds=folds,
        method=method,
        description=description,
        rarest_in_fold=rarest,
        notes=notes,
    )


def split_by_group(
    X: pd.DataFrame,
    y: Any,
    task: str,
    groups: pd.Series,
    column: str,
    cv: int,
    test_size: float,
    seed: int,
) -> Split:
    """Keep every group's rows together: in the test set, and in each validation fold."""
    n_groups = int(groups.nunique())
    if n_groups < MIN_GROUPS:
        raise PlainMLError(
            f"'{column}' has only {n_groups} different value{'s' if n_groups != 1 else ''}; "
            f"testing on unseen ones needs at least {MIN_GROUPS}.",
            hint="Pick a column with more values for --group, or leave it out.",
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # "least populated class" chatter
        if task == CLASSIFICATION:
            parts = min(n_groups, max(2, round(1 / test_size)))
            outer: Any = StratifiedGroupKFold(n_splits=parts, shuffle=True, random_state=seed)
            train, test = next(outer.split(X, y, groups))
        else:
            outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
            train, test = next(outer.split(X, y, groups))
        X_train, X_test = X.iloc[train], X.iloc[test]
        y_train, y_test = y.iloc[train], y.iloc[test]
        if task == CLASSIFICATION and pd.Series(np.asarray(y_train)).nunique() < 2:
            raise PlainMLError(
                f"The training rows' '{column}' values all share one class, so there's nothing for "
                "a model to tell apart.",
                hint="Each class needs rows from several groups; leave out --group, or add data.",
            )
        g_train = groups.iloc[train]
        train_groups = int(g_train.nunique())
        most = max(2, min(cv, train_groups))

        def make(k: int) -> Folds:
            inner: Any = (
                StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
                if task == CLASSIFICATION
                else GroupKFold(n_splits=k)
            )
            return list(inner.split(X_train, y_train, g_train))

        splits, folds, partial = _fit_folds(make, most, y_train, task)

    notes = []
    if folds < cv:
        notes.append(
            f"Using {folds}-fold cross-validation: the training rows hold {train_groups} different "
            f"'{column}' values."
        )
    if partial:
        notes.append(
            f"Some validation folds train without a rare class: its rows sit in only a few '{column}' values."
        )
    test_groups = int(groups.iloc[test].nunique())
    description = (
        f"The {len(test):,} test rows come from {test_groups} of the {n_groups} '{column}' values, "
        "which no model saw while training; cross-validation keeps each value's rows together too."
    )
    return Split(
        X_train,
        X_test,
        y_train,
        y_test,
        cv=splits,
        folds=folds,
        method=GROUP,
        description=description,
        by=column,
        rarest_in_fold=_rarest(splits, y_train) if task == CLASSIFICATION else None,
        notes=notes,
    )


def split_by_time(
    X: pd.DataFrame,
    y: Any,
    task: str,
    times: pd.Series,
    column: str,
    cv: int,
    test_size: float,
) -> Split:
    """Test on the latest rows; validate on rows that come after the ones trained on."""
    n = len(X)
    order = np.argsort(times.to_numpy(), kind="stable")
    ordered = times.iloc[order]
    n_test = max(1, math.ceil(test_size * n))
    cutoff = ordered.iloc[n - n_test]
    in_test = (ordered >= cutoff).to_numpy()  # rows tied with the cutoff all go to the test
    train, test = order[~in_test], order[in_test]
    if len(train) < MIN_TIME_TRAIN_ROWS:
        raise PlainMLError(
            f"Only {len(train)} rows come before the latest {fmt_pct(test_size, 0)} of '{column}', "
            "too few to train on.",
            hint="Many rows share the same time; use a finer time column, or a smaller --test-size.",
        )
    X_train, X_test = X.iloc[train], X.iloc[test]
    y_train, y_test = y.iloc[train], y.iloc[test]
    n_train = len(train)
    most = max(2, min(cv, n_train - 1))

    # Each fold trains on everything before its validation part. For classification, the first
    # fold must already hold every class, so validation starts once they have all shown up.
    labels = np.asarray(y_train) if task == CLASSIFICATION else None
    if labels is not None and len(set(labels)) < 2:
        raise PlainMLError(
            f"The rows before the latest {len(test):,} by '{column}' hold only one class, so there's "
            "nothing for a model to tell apart.",
            hint="The other classes only appear at the end; leave out --time, or use a smaller --test-size.",
        )
    plan = _time_folds(n_train, most, _rows_until(labels, None))
    partial = False
    if plan is None and labels is not None:
        plan = _time_folds(n_train, most, _rows_until(labels, 2))
        partial = True
    if plan is None:
        raise PlainMLError(
            f"The earliest rows by '{column}' hold only one class, so no model can be trained "
            "on them and checked on later ones.",
            hint="Leave out --time, or add data from before the other classes appear.",
        )
    folds, size, start = plan
    splits = list(TimeSeriesSplit(n_splits=folds, test_size=size).split(X_train))
    notes = []
    if folds < cv:
        notes.append(
            f"Using {folds}-fold cross-validation: there are only {n_train} training rows."
        )
    if start:
        notes.append(
            f"Cross-validation starts after the first {start:,} training rows by '{column}', "
            + (
                "once two of the classes have shown up."
                if partial
                else "once every class has shown up."
            )
        )
    if partial:
        notes.append("Some validation folds train without a rare class: it only shows up later on.")
    description = (
        f"The test rows are the latest {len(test):,} ({fmt_pct(len(test) / n, 0)}) by '{column}', "
        f"from {_show_time(cutoff)} on; cross-validation also always trains on earlier rows and "
        "scores later ones."
    )
    return Split(
        X_train,
        X_test,
        y_train,
        y_test,
        cv=splits,
        folds=folds,
        method=TIME,
        description=description,
        by=column,
        rarest_in_fold=_rarest(splits, y_train) if task == CLASSIFICATION else None,
        notes=notes,
    )
