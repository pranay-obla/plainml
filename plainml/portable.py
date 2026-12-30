"""Write a trained model as plain numbers, for the Go server in ``plainml/goserver``.

A pickled model needs Python and the exact libraries it was trained with. This turns the
same model into a file of numbers (tree splits, coefficients, medians, category lists...)
that a small program can read without either, and that can't run code when it's opened.

The file is gzipped: the magic bytes, the length of a JSON header, the header, then the
arrays it points to. The header describes the model as nested steps, such as "a weighted
mean of two pipelines, each preparing the row in the same way and then adding up trees".

It also holds made-up rows with the answers Python gives for them. The Go server checks
itself against those when it starts, and won't start if it disagrees.
"""

from __future__ import annotations

import gzip
import json
import struct
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from plainml.errors import PlainMLError
from plainml.evaluation import predict_proba_safe
from plainml.preprocessing import MISSING_CATEGORY, ColumnPrep, inner_pipeline, preprocess_step
from plainml.tasks import CLASSIFICATION, REGRESSION

MAGIC = b"PLAINML1"
CHECK_ROWS = 48
_UNSEEN = "a value the model never saw"

Node = dict[str, Any]


def _unsupported(what: str, hint: str | None = None) -> PlainMLError:
    return PlainMLError(
        f"The Go server can't run this model: {what}.",
        hint=hint or "Leave out --go to deploy it with the Python server, which runs every model.",
    )


class _Writer:
    """Collects the arrays and preprocessing steps while a model is being translated."""

    def __init__(self) -> None:
        self.blobs: list[bytes] = []
        self.size = 0
        self.preps: list[Node] = []
        self._seen: dict[str, int] = {}

    def array(self, values: Any, dtype: str = "f8") -> Node:
        """Store an array (row by row if it has two dimensions) and return a pointer to it."""
        data = np.ascontiguousarray(values, dtype="<" + dtype)
        raw = data.tobytes()
        pointer = {"dtype": dtype, "at": self.size, "n": int(data.size)}
        self.blobs.append(raw)
        self.size += len(raw)
        return pointer

    def prep(self, pipeline: Any) -> int:
        """Store a preprocessing step. Ensemble members usually share one, so repeats are reused."""
        node = _prep(preprocess_step(pipeline))
        key = json.dumps(node, sort_keys=True)
        if key not in self._seen:
            self._seen[key] = len(self.preps)
            self.preps.append(node)
        return self._seen[key]


# --- preparing a row ---------------------------------------------------------------------


def _onehot_columns(onehot: Any) -> list[Node]:
    """Which output column each category lights up, read off the encoder's own answers."""
    known = [np.asarray(c, dtype=object) for c in onehot.categories_]
    rows = max(len(c) for c in known)
    # row r holds each column's r-th category (its last one, once it runs out)
    grid = np.array([[c[min(r, len(c) - 1)] for c in known] for r in range(rows)], dtype=object)
    # every category lights up exactly one output, and outputs are in column order
    lit = np.nonzero(onehot.transform(grid))[1].reshape(rows, len(known))
    unseen = np.nonzero(onehot.transform(np.full((1, len(known)), _UNSEEN, dtype=object)))[1]
    columns = []
    for j, categories in enumerate(known):
        first, last = int(lit[:, j].min()), int(lit[:, j].max())
        other = [int(u) for u in unseen if first <= u <= last]
        columns.append(
            {
                "values": {str(c): int(lit[r, j]) for r, c in enumerate(categories)},
                "other": other[0] if other else -1,
            }
        )
    return columns


def _prep(preprocess: Any) -> Node:
    prep: ColumnPrep = preprocess.named_steps["prep"]
    encode = preprocess.named_steps["encode"]
    node: Node = {
        "numeric": list(prep.numeric),
        "dates": [{"name": c, "format": prep.date_formats_.get(c)} for c in prep.datetime],
        "categorical": list(prep.categorical),
        "missing_category": MISSING_CATEGORY,
        "text": [],
    }
    for name, transformer, columns in encode.transformers_:
        if name == "num":
            imputer, scale = transformer.named_steps["impute"], transformer.named_steps["scale"]
            flagged = imputer.indicator_.features_ if imputer.indicator_ is not None else []
            node["median"] = np.nan_to_num(imputer.statistics_.astype(float)).tolist()
            node["flagged"] = [int(i) for i in flagged]
            node["mean"] = scale.mean_.tolist()
            node["scale"] = scale.scale_.tolist()
        elif name == "cat":
            onehot = transformer.named_steps["onehot"]
            node["onehot"] = _onehot_columns(onehot)
            node["onehot_width"] = len(onehot.get_feature_names_out())
        elif name.startswith("text"):
            node["text"].append(
                {
                    "name": columns,
                    "words": {w: int(i) for w, i in transformer.vocabulary_.items()},
                    "idf": np.asarray(transformer.idf_, dtype=float).tolist(),
                }
            )
    return node


# --- models ------------------------------------------------------------------------------

LINEAR = {
    "LinearRegression",
    "RidgeCV",
    "LassoCV",
    "ElasticNetCV",
    "BayesianRidge",
    "HuberRegressor",
    "TheilSenRegressor",
    "SGDRegressor",
    "LinearSVR",
    "PLSRegression",
}
LINEAR_EXP = {"PoissonRegressor", "GammaRegressor", "TweedieRegressor"}
LINEAR_CLASSIFIERS = {
    "LogisticRegression": "softmax",
    "LinearDiscriminantAnalysis": "softmax",
    "SGDClassifier": "ovr",
    "RidgeClassifierCV": "",  # no probabilities of their own: only used inside a calibrator
    "LinearSVC": "",
}


def _linear(w: _Writer, model: Any, link: str) -> Node:
    coef = np.atleast_2d(np.asarray(model.coef_, dtype=float))
    intercept = np.broadcast_to(np.ravel(model.intercept_).astype(float), (coef.shape[0],))
    if type(model).__name__ == "PLSRegression":  # it centres the columns first
        intercept = np.ravel(model.predict(np.zeros((1, coef.shape[1]))))
    return {"kind": "linear", "coef": w.array(coef), "bias": intercept.tolist(), "link": link}


def _classifier_link(outputs: int, link: str) -> str:
    return "sigmoid" if outputs == 1 else link


def _trees(w: _Writer, trees: list[dict[str, np.ndarray]], width: int = 1, **options: Any) -> Node:
    """Join trees into one table of splits and one of leaves.

    A child is a row in the splits table, or ``-1 - leaf`` when it's a leaf.
    """
    roots, split_at, leaf_at = [], 0, 0
    parts: dict[str, list[np.ndarray]] = {
        k: [] for k in ("feature", "threshold", "left", "right", "leaf")
    }
    for tree in trees:
        is_leaf = tree["left"] < 0
        place = np.where(
            is_leaf, -1 - (leaf_at + np.cumsum(is_leaf) - 1), split_at + np.cumsum(~is_leaf) - 1
        )
        roots.append(int(place[0]))
        parts["feature"].append(tree["feature"][~is_leaf])
        parts["threshold"].append(tree["threshold"][~is_leaf])
        parts["left"].append(place[tree["left"][~is_leaf]])
        parts["right"].append(place[tree["right"][~is_leaf]])
        parts["leaf"].append(tree["value"][is_leaf].reshape(-1, width))
        split_at += int((~is_leaf).sum())
        leaf_at += int(is_leaf.sum())
    joined = {k: np.concatenate(v) for k, v in parts.items()}
    return {
        "kind": "trees",
        "roots": roots,
        "feature": w.array(joined["feature"], "i4"),
        "threshold": w.array(joined["threshold"]),
        "left": w.array(joined["left"], "i4"),
        "right": w.array(joined["right"], "i4"),
        "leaf": w.array(joined["leaf"], "f4" if width > 1 else "f8"),
        "width": width,
        "outputs": width,
        "bias": [0.0],
        "link": "",
        **options,
    }


def _sklearn_tree(tree: Any, *, classes: int = 0, scale: float = 1.0) -> dict[str, np.ndarray]:
    value = tree.value[:, 0, :]
    if classes:  # older scikit-learn stores counts, newer stores shares
        value = value / value.sum(axis=1, keepdims=True)
    return {
        "feature": tree.feature,
        "threshold": tree.threshold,
        "left": tree.children_left,
        "right": tree.children_right,
        "value": value * scale,
    }


def _forest(w: _Writer, model: Any, members: list[Any], features: list[Any] | None = None) -> Node:
    classes = len(model.classes_) if hasattr(model, "classes_") else 0
    if classes and any(len(m.classes_) != classes for m in members):
        raise _unsupported("some of its trees never saw every class")
    trees = [_sklearn_tree(m.tree_, classes=classes) for m in members]
    for tree, used in zip(trees, features or [], strict=False):  # bagging can shuffle columns
        inner = tree["left"] >= 0
        tree["feature"] = np.where(inner, np.asarray(used)[tree["feature"]], -2)
    return _trees(w, trees, max(1, classes), outputs=max(1, classes), mean=True, float32=True)


def _gradient_boosting(w: _Writer, model: Any, link: bool) -> Node:
    width = model.n_features_in_
    start = np.ravel(model._raw_predict_init(np.zeros((1, width), dtype=np.float32)))
    rounds, outputs = model.estimators_.shape
    trees = [
        _sklearn_tree(model.estimators_[i, k].tree_, scale=model.learning_rate)
        for i in range(rounds)
        for k in range(outputs)
    ]
    return _trees(
        w,
        trees,
        outputs=outputs,
        bias=start.astype(float).tolist(),
        float32=True,
        link=_classifier_link(outputs, "softmax") if link else "",
    )


def _hist_gradient_boosting(w: _Writer, model: Any, link: bool) -> Node:
    trees = []
    for stage in model._predictors:
        for predictor in stage:
            nodes = predictor.nodes
            if nodes["is_categorical"].any():
                raise _unsupported("it splits on categories directly")
            leaf = nodes["is_leaf"].astype(bool)
            trees.append(
                {
                    "feature": nodes["feature_idx"],
                    "threshold": nodes["num_threshold"],
                    "left": np.where(leaf, -1, nodes["left"].astype(np.int64)),
                    "right": np.where(leaf, -1, nodes["right"].astype(np.int64)),
                    "value": nodes["value"],
                }
            )
    outputs = len(model._predictors[0])
    return _trees(
        w,
        trees,
        outputs=outputs,
        bias=np.ravel(model._baseline_prediction).astype(float).tolist(),
        link=_classifier_link(outputs, "softmax") if link else "",
    )


def _xgboost(w: _Writer, model: Any, link: bool) -> Node:
    booster = model.get_booster()
    learner = json.loads(booster.save_raw("json"))["learner"]
    if learner["gradient_booster"]["name"] != "gbtree":
        raise _unsupported("it's an XGBoost model without ordinary trees")
    stored = learner["gradient_booster"]["model"]
    outputs = max(1, int(learner["learner_model_param"]["num_class"]))
    trees = []
    for tree in stored["trees"]:
        if any(tree.get("split_type", [])):
            raise _unsupported("it splits on categories directly")
        values = np.asarray(tree["split_conditions"], dtype=np.float32).astype(float)
        trees.append(
            {
                "feature": np.asarray(tree["split_indices"]),
                "threshold": values,
                "left": np.asarray(tree["left_children"]),
                "right": np.asarray(tree["right_children"]),
                "value": values,  # XGBoost keeps a leaf's value where a split has its threshold
            }
        )
    base = _xgboost_base(model, outputs)
    return _trees(
        w,
        trees,
        outputs=outputs,
        group=[int(g) for g in stored["tree_info"]],
        bias=base,
        float32=True,
        strict=True,  # goes left when below the threshold, not when equal to it
        link=_classifier_link(outputs, "softmax") if link else "",
    )


def _xgboost_base(model: Any, outputs: int) -> list[float]:
    """The score every row starts from. How it's stored changed between versions, so measure it."""
    import xgboost as xgb

    row = np.zeros((1, model.n_features_in_), dtype=np.float32)
    booster = model.get_booster()
    total = np.ravel(booster.predict(xgb.DMatrix(row), output_margin=True)).astype(float)
    # what's left of the score once the row's leaves are taken off
    leaves = np.ravel(booster.predict(xgb.DMatrix(row), pred_leaf=True)).astype(int)
    stored = json.loads(booster.save_raw("json"))["learner"]["gradient_booster"]["model"]
    for leaf, tree, group in zip(leaves, stored["trees"], stored["tree_info"], strict=True):
        total[group] -= float(np.float32(tree["split_conditions"][leaf]))
    return [float(t) for t in total[:outputs]]


def _lightgbm(w: _Writer, model: Any, link: bool) -> Node:
    stored = model.booster_.dump_model()
    if stored.get("average_output"):
        raise _unsupported("it's a LightGBM random forest")
    outputs = int(stored["num_tree_per_iteration"])
    trees = []
    for tree in stored["tree_info"]:
        rows: list[list[float]] = []  # feature, threshold, left, right, value

        def add(node: dict[str, Any], rows: list[list[float]] = rows) -> int:
            place = len(rows)
            if "split_feature" not in node:
                rows.append([-2, 0.0, -1, -1, node["leaf_value"]])
                return place
            if node["decision_type"] != "<=" or node["missing_type"] == "Zero":
                raise _unsupported("it splits on categories directly")
            rows.append([node["split_feature"], node["threshold"], 0, 0, 0.0])
            rows[place][2] = add(node["left_child"])
            rows[place][3] = add(node["right_child"])
            return place

        add(tree["tree_structure"])
        feature, threshold, left, right, value = np.asarray(rows, dtype=float).T
        trees.append(
            {
                "feature": feature.astype(int),
                "threshold": threshold,
                "left": left.astype(int),
                "right": right.astype(int),
                "value": value,
            }
        )
    return _trees(
        w,
        trees,
        outputs=outputs,
        link=_classifier_link(outputs, "softmax") if link else "",
    )


def _catboost(w: _Writer, model: Any, link: bool) -> Node:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "model.json"
        model.save_model(str(path), format="json")
        stored = json.loads(path.read_text(encoding="utf-8"))
    info = stored["features_info"]
    if "oblivious_trees" not in stored or info.get("categorical_features") or info.get("ctrs"):
        raise _unsupported("it's a CatBoost model with uneven trees or its own categories")
    flat = [f["flat_feature_index"] for f in info["float_features"]]
    scale, bias = stored["scale_and_bias"]
    outputs = len(bias)
    trees = stored["oblivious_trees"]
    splits = [t.get("splits") or [] for t in trees]
    return {
        "kind": "even_trees",
        "depth": [len(s) for s in splits],
        "feature": w.array([flat[s["float_feature_index"]] for t in splits for s in t], "i4"),
        "threshold": w.array([s["border"] for t in splits for s in t]),
        "leaf": w.array(np.concatenate([np.asarray(t["leaf_values"], float) for t in trees])),
        "outputs": outputs,
        "scale": float(scale),
        "bias": [float(b) for b in bias],
        "link": _classifier_link(outputs, "softmax") if link else "",
    }


def _mlp(w: _Writer, model: Any) -> Node:
    if model.activation != "relu":
        raise _unsupported(f"its network uses {model.activation}")
    link = {"identity": "", "logistic": "sigmoid", "softmax": "softmax"}[model.out_activation_]
    return {
        "kind": "network",
        "layers": [
            {"inputs": c.shape[0], "weights": w.array(c.T), "bias": b.astype(float).tolist()}
            for c, b in zip(model.coefs_, model.intercepts_, strict=True)
        ],
        "link": link,
    }


def _naive_bayes(w: _Writer, model: Any) -> Node:
    variance = model.var_
    start = np.log(model.class_prior_) - 0.5 * np.log(2 * np.pi * variance).sum(axis=1)
    return {
        "kind": "gaussian",
        "mean": w.array(model.theta_),
        "variance": w.array(variance),
        "bias": start.tolist(),
        "link": "softmax",
    }


def _svm(w: _Writer, model: Any) -> Node:
    if model.kernel != "rbf":
        raise _unsupported(f"it's a support vector machine with a {model.kernel} kernel")
    node = {
        "kind": "svm",
        "gamma": float(model._gamma),
        "vectors": w.array(model.support_vectors_),
        "inputs": int(model.support_vectors_.shape[1]),
        "coef": w.array(model._dual_coef_),
        "bias": np.ravel(model._intercept_).astype(float).tolist(),
    }
    if hasattr(model, "classes_"):
        if not len(model.probA_):
            raise _unsupported("it's a support vector machine without probabilities")
        node["counts"] = [int(n) for n in model.n_support_]
        node["prob_a"] = np.asarray(model.probA_, dtype=float).tolist()
        node["prob_b"] = np.asarray(model.probB_, dtype=float).tolist()
    return node


def _calibrated(w: _Writer, model: Any) -> Node:
    """Averages of a model's scores passed through a curve per class."""
    import sklearn.calibration

    # Newer scikit-learn fits the curves on probabilities, as log-odds when the curve is a
    # sigmoid. Older versions fit them on raw scores where a model has any.
    from_odds = hasattr(sklearn.calibration, "_get_calibration_logits")
    members = []
    for member in model.calibrated_classifiers_:
        if len(member.estimator.classes_) != len(model.classes_):
            raise _unsupported("part of its calibration never saw every class")
        curves = []
        for curve in member.calibrators:
            if type(curve).__name__ == "IsotonicRegression":
                xs, ys = curve.X_thresholds_, curve.y_thresholds_
                curves.append(
                    {"x": np.asarray(xs, float).tolist(), "y": np.asarray(ys, float).tolist()}
                )
            elif hasattr(curve, "a_"):
                curves.append({"a": float(curve.a_), "b": float(curve.b_)})
            else:
                raise _unsupported(f"it's calibrated with {type(curve).__name__}")
        inner = member.estimator
        chances = hasattr(inner, "predict_proba") and (
            from_odds or not hasattr(inner, "decision_function")
        )
        node: Node = {
            "kind": "calibrated",
            "model": _translate(w, member.estimator, link=chances),
            "curves": curves,
        }
        if chances and from_odds and member.method == "sigmoid":
            # probabilities are kept this far from 0 and 1, by how precisely they're stored
            node["odds"] = float(np.finfo(_chance_dtype(member.estimator)).eps)
        members.append(node)
    return {"kind": "mean", "models": members, "weights": [1.0] * len(members)}


def _chance_dtype(model: Any) -> type:
    """How precisely a model stores its probabilities: XGBoost uses 32 bits, the rest 64."""
    while True:
        if hasattr(model, "named_steps"):
            model = model.named_steps["model"]
        elif hasattr(model, "estimator_"):
            model = model.estimator_
        else:
            return np.float32 if type(model).__name__.startswith("XGB") else np.float64


def _translate(w: _Writer, model: Any, link: bool = True) -> Node:
    """Describe a fitted model. Without ``link``, stop at the raw scores."""
    name = type(model).__name__
    if hasattr(model, "named_steps"):
        return {
            "kind": "pipeline",
            "prep": w.prep(model),
            "model": _translate(w, model.named_steps["model"], link),
        }
    if name in ("LabelEncodedClassifier", "RANSACRegressor"):
        return _translate(w, model.estimator_, link)
    if name == "TransformedTargetRegressor":
        return {"kind": "expm1", "model": _translate(w, model.regressor_)}
    if name in ("VotingClassifier", "VotingRegressor"):
        weights = model.weights if model.weights is not None else [1.0] * len(model.estimators_)
        return {
            "kind": "mean",
            "models": [_translate(w, m) for m in model.estimators_],
            "weights": [float(x) for x in weights],
        }
    if name in ("StackingClassifier", "StackingRegressor"):
        if any(m not in ("predict_proba", "predict") for m in model.stack_method_):
            raise _unsupported("its stacked models don't all give probabilities")
        return {
            "kind": "stack",
            "models": [_translate(w, m) for m in model.estimators_],
            "final": _translate(w, model.final_estimator_, link),
        }
    if name == "CalibratedClassifierCV":
        return _calibrated(w, model)
    if name in ("DummyRegressor", "DummyClassifier"):
        value = model.constant_ if name == "DummyRegressor" else model.class_prior_
        return {"kind": "constant", "bias": np.ravel(value).astype(float).tolist()}
    if name in LINEAR:
        return _linear(w, model, "")
    if name in LINEAR_EXP:
        return _linear(w, model, "exp")
    if name in LINEAR_CLASSIFIERS:
        outputs = np.atleast_2d(model.coef_).shape[0]
        kind = LINEAR_CLASSIFIERS[name]
        return _linear(w, model, _classifier_link(outputs, kind) if link and kind else "")
    if name in ("DecisionTreeClassifier", "DecisionTreeRegressor"):
        return _forest(w, model, [model])
    if name in (
        "RandomForestClassifier",
        "RandomForestRegressor",
        "ExtraTreesClassifier",
        "ExtraTreesRegressor",
    ):
        return _forest(w, model, list(model.estimators_))
    if name in ("BaggingClassifier", "BaggingRegressor"):
        return _forest(w, model, list(model.estimators_), list(model.estimators_features_))
    if name in ("GradientBoostingClassifier", "GradientBoostingRegressor"):
        return _gradient_boosting(w, model, link and hasattr(model, "classes_"))
    if name in ("HistGradientBoostingClassifier", "HistGradientBoostingRegressor"):
        return _hist_gradient_boosting(w, model, link and hasattr(model, "classes_"))
    if name in ("XGBClassifier", "XGBRegressor"):
        return _xgboost(w, model, link and hasattr(model, "classes_"))
    if name in ("LGBMClassifier", "LGBMRegressor"):
        return _lightgbm(w, model, link and hasattr(model, "classes_"))
    if name in ("CatBoostClassifier", "CatBoostRegressor"):
        return _catboost(w, model, link and name == "CatBoostClassifier")
    if name in ("TextLabelMLPClassifier", "MLPClassifier", "MLPRegressor"):
        return _mlp(w, model)
    if name == "GaussianNB":
        return _naive_bayes(w, model)
    if name in ("SVC", "SVR") and link:
        return _svm(w, model)
    raise _unsupported(
        f"it uses {name}",
        hint="Retrain without that model (plainml train ... --exclude NAME; plainml models lists the "
        "names), or leave out --go to deploy it with the Python server.",
    )


# --- rows for the server to check itself with --------------------------------------------


def _check_rows(pipeline: Any, seed: int = 0) -> list[dict[str, Any]]:
    """Made-up rows that exercise every column: numbers, money, dates, blanks, unseen values."""
    preprocess = preprocess_step(pipeline)
    prep: ColumnPrep = preprocess.named_steps["prep"]
    parts = {name: (t, c) for name, t, c in preprocess.named_steps["encode"].transformers_}
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(CHECK_ROWS):
        row: dict[str, Any] = {}
        for j, column in enumerate(prep.numeric):
            impute, scale = (parts["num"][0].named_steps[s] for s in ("impute", "scale"))
            middle = float(np.nan_to_num(impute.statistics_[j]))
            value = middle + float(scale.scale_[j]) * float(rng.normal(0, 1.5))
            row[column] = f"${value:,.2f}" if r % 8 == 7 and value >= 0 else float(f"{value:.6g}")
        for column in prep.datetime:
            when = pd.Timestamp("2015-01-01") + pd.Timedelta(minutes=int(rng.integers(6_000_000)))
            row[column] = when.strftime(prep.date_formats_.get(column) or "%Y-%m-%d %H:%M:%S")
        for j, column in enumerate(prep.categorical):
            known = parts["cat"][0].named_steps["onehot"].categories_[j]
            row[column] = _UNSEEN if rng.random() < 0.05 else str(rng.choice(known))
        for j, column in enumerate(prep.text):
            words = sorted(parts[f"text{j}"][0].vocabulary_)
            row[column] = ", ".join(rng.choice(words, size=6)) + " Unheard-of."
        if r:  # the first row is complete
            for column in prep.input_columns:
                if rng.random() < 0.08:
                    row[column] = None
        rows.append(row)
    return rows


def _checks(model: Any, pipeline: Any, classes: list[Any] | None) -> Node:
    rows = _check_rows(pipeline)
    frame = pd.DataFrame(rows, columns=list(rows[0]))
    if classes is None:
        return {"rows": rows, "values": np.ravel(model.predict(frame)).astype(float).tolist()}
    proba = predict_proba_safe(model, frame)
    if proba is None:
        raise _unsupported("it doesn't give probabilities")
    places = {c: i for i, c in enumerate(classes)}
    answers = np.asarray(model.predict(frame)).tolist()
    return {"rows": rows, "values": proba.tolist(), "answers": [places[a] for a in answers]}


def _member_pipeline(model: Any) -> Any:
    """Any one preprocess→model pipeline inside ``model``."""
    found = inner_pipeline(model)
    if found is not None:
        return found
    for inside in ("estimator_", "calibrated_classifiers_", "estimators_", "estimator"):
        part = getattr(model, inside, None)
        if part is None:
            continue
        found = _member_pipeline(part[0] if isinstance(part, list) else part)
        if found is not None:
            return found
    return None


def _without_nan(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _without_nan(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_without_nan(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    return None if isinstance(value, float) and not np.isfinite(value) else value


def write_portable(model: Any, meta: dict[str, Any], path: str | Path) -> Path:
    """Write ``model`` as a file the Go server can load. Raises if it uses an unsupported model."""
    from plainml.serve import describe

    task = meta.get("task")
    if task not in (CLASSIFICATION, REGRESSION) or meta.get("label_maps"):
        raise _unsupported(f"it covers classification and regression, and this is a {task} model")
    pipeline = _member_pipeline(model)
    if pipeline is None:
        raise _unsupported("it wasn't trained by plainml")
    classes = np.asarray(model.classes_).tolist() if task == CLASSIFICATION else None
    writer = _Writer()
    header: Node = {
        "task": task,
        "target": (meta.get("targets") or ["target"])[0],
        "features": list(meta.get("features") or []),
        "classes": classes,
        "class_names": [str(c) for c in classes] if classes is not None else None,
        "threshold": None,
        "describe": describe(meta),
    }
    inner = model
    if type(model).__name__ == "TunedThresholdClassifierCV":
        inner = model.estimator_
        header["threshold"] = float(model.best_threshold_)
    header["model"] = _translate(writer, inner)
    header["prep"] = writer.preps
    header["check"] = _checks(model, pipeline, classes)
    encoded = json.dumps(_without_nan(header), default=str, allow_nan=False).encode()
    path = Path(path)
    # no timestamp in the gzip header, so the same model always gives the same file
    with path.open("wb") as raw, gzip.GzipFile("", "wb", 6, raw, mtime=0) as out:
        out.write(MAGIC + struct.pack("<Q", len(encoded)) + encoded)
        for blob in writer.blobs:
            out.write(blob)
    return path
