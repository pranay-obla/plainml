"""Weighted ensembles: pick a mix of models from their cross-validation predictions.

Every model's predictions on the rows it didn't train on (its out-of-fold predictions) are kept.
The mix is grown one model at a time, always adding whichever model (again, if need be) improves
the run's metric most, which is greedy ensemble selection (Caruana et al., 2004). How often a model
was added is its weight. The mix is scored from the same predictions, so it needs no extra training.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from plainml.evaluation import predict_proba_safe
from plainml.tasks import CLASSIFICATION

ROUNDS = 25  # models added, with repeats; the best prefix of the 25 is kept
POOL = 10  # only the best few single models are mixed
POOL_BYTES = 1.5e9  # keep at most this much in out-of-fold predictions


class Replay(ClassifierMixin, BaseEstimator):
    """Stands in for a fitted classifier and gives back stored probabilities, for the scorers."""

    def __init__(self, classes: Any = None, proba: Any = None):
        self.classes = classes
        self.proba = proba

    @property
    def classes_(self) -> np.ndarray:
        return np.asarray(self.classes)

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.asarray(self.proba)

    def predict(self, X: Any) -> np.ndarray:
        return self.classes_[np.asarray(self.proba).argmax(axis=1)]


class ReplayRegressor(RegressorMixin, BaseEstimator):
    """Stands in for a fitted regressor and gives back stored predictions, for the scorers."""

    def __init__(self, values: Any = None):
        self.values = values

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.values)


def fold_classes(y: Any) -> np.ndarray | None:
    """The classes in a fixed order, to line up every model's probability columns."""
    try:
        return np.unique(np.asarray(y))
    except TypeError:  # labels of mixed types can't be sorted
        return None


def fold_predictions(model: Any, X: Any, task: str, classes: np.ndarray | None) -> Any:
    """A fitted model's predictions on one fold's held-out rows, or None if they can't be mixed."""
    if task != CLASSIFICATION:
        return np.asarray(model.predict(X), dtype=float).ravel()
    if classes is None:
        return None
    proba = predict_proba_safe(model, X)
    if proba is None:
        return None
    position = {c: i for i, c in enumerate(classes.tolist())}
    out = np.zeros((len(proba), len(classes)), dtype=np.float32)
    try:
        for j, label in enumerate(np.asarray(model.classes_).tolist()):
            out[:, position[label]] = proba[:, j]
    except (AttributeError, KeyError, IndexError):
        return None
    return out


def pool_size(rows: int, n_classes: int) -> int:
    """How many models' predictions to keep: up to POOL, fewer on very large data."""
    width = 4 * n_classes if n_classes else 8  # float32 probabilities, or float64 values
    return int(max(3, min(POOL, POOL_BYTES // max(1, rows * width))))


def score_folds(
    scorer: Callable[..., float],
    predictions: Sequence[Any],
    truths: Sequence[Any],
    task: str,
    classes: np.ndarray | None,
) -> np.ndarray:
    """One score per fold (bigger is better, as with every sklearn scorer)."""
    scores = []
    for predicted, truth in zip(predictions, truths, strict=True):
        model = Replay(classes, predicted) if task == CLASSIFICATION else ReplayRegressor(predicted)
        scores.append(scorer(model, None, truth))
    return np.asarray(scores, dtype=float)


def _mean(scores: np.ndarray) -> float:
    finite = scores[~np.isnan(scores)]
    return float(finite.mean()) if finite.size else -np.inf


def blend(members: Mapping[str, Sequence[Any]], weights: dict[str, int]) -> list[Any]:
    """The weighted average of the members' predictions, fold by fold."""
    total = sum(weights.values())
    folds = len(next(iter(members.values())))
    return [
        sum(members[key][f] * (count / total) for key, count in weights.items())
        for f in range(folds)
    ]


def select(
    members: Mapping[str, Sequence[Any]],
    truths: Sequence[Any],
    scorer: Callable[..., float],
    task: str,
    classes: np.ndarray | None,
    rounds: int = ROUNDS,
    stop: float = float("inf"),
) -> dict[str, int]:
    """Greedy ensemble selection, with repeats. Returns each chosen model's weight (a count).

    At ``stop`` (a time.monotonic() moment) it settles for the best mix found so far.
    """
    counts: Counter[str] = Counter()
    sums: list[Any] | None = None
    best_score, best_counts = -np.inf, Counter[str]()
    for step in range(1, rounds + 1):
        trials = []
        for key, predicted in members.items():
            if time.monotonic() > stop:
                return dict(best_counts)
            mixed = [(p if sums is None else sums[f] + p) / step for f, p in enumerate(predicted)]
            trials.append((_mean(score_folds(scorer, mixed, truths, task, classes)), key))
        score, key = max(trials, key=lambda t: t[0])  # first of equals: the better single model
        counts[key] += 1
        added = members[key]
        sums = list(added) if sums is None else [s + p for s, p in zip(sums, added, strict=True)]
        if score > best_score:
            best_score, best_counts = score, counts.copy()
    return dict(best_counts)
