"""TabPFN: when it's tried, when it's skipped, and that it trains like any other model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import plainml
from plainml import registry
from plainml.errors import is_installed
from plainml.registry import select_models


def test_tabpfn_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    limits = registry.REGISTRY["tabpfn"].limits
    assert limits is not None
    monkeypatch.setattr(registry, "_has_gpu", lambda: True)
    assert limits(np.arange(500) % 3, "classification") is None
    assert "10 classes" in (limits(np.arange(500) % 12, "classification") or "")
    assert limits(np.linspace(0, 1, 500), "regression") is None  # many values, but not classes
    monkeypatch.setattr(registry, "_has_gpu", lambda: False)
    assert "GPU" in (limits(np.arange(2000) % 2, "classification") or "")
    assert limits(np.arange(800) % 2, "classification") is None


def test_tabpfn_is_skipped_on_big_tables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry.ModelSpec, "available", property(lambda self: True))
    big = select_models("classification", n_rows=20_000, y=np.zeros(20))
    assert "tabpfn" in big.skipped and "tabpfn" not in [s.key for s in big.specs]


def test_tabpfn_trains_predicts_and_explains() -> None:
    if not is_installed("tabpfn"):  # not importorskip: importing torch first is the bug below
        pytest.skip("tabpfn isn't installed")
    try:
        registry._tabpfn("classification", registry.BuildOptions())
    except plainml.errors.PlainMLError as exc:  # installed, but not loadable with these libraries
        pytest.skip(str(exc))
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(150, 4)), columns=list("abcd"))
    frame["y"] = np.where(frame["a"] + frame["b"] > 0, "yes", "no")
    result = plainml.train(
        frame, target="y", models=["lightgbm", "tabpfn"], ensemble=False, cv=3, verbose=False
    )
    row = result.leaderboard.set_index("key").loc["tabpfn"]
    assert row["status"] == "ok", row["note"]
    out = plainml.predict(result.run_dir, frame)
    assert (out["predicted_y"] == frame["y"]).mean() > 0.8


def test_boosters_survive_torch() -> None:
    """If PyTorch's OpenMP runs before LightGBM's or XGBoost's, they segfault later (macOS)."""
    import subprocess
    import sys

    pytest.importorskip("torch")
    pytest.importorskip("lightgbm")
    pytest.importorskip("xgboost")
    code = (
        "import numpy as np\n"
        "from plainml.deep import _torch\n"
        "_torch().randn(200, 200).sum().item()\n"
        "import lightgbm, xgboost\n"
        "X = np.random.default_rng(0).normal(size=(500, 5))\n"
        "lightgbm.LGBMClassifier(verbose=-1, n_estimators=20).fit(X, X[:, 0] > 0)\n"
        "xgboost.XGBClassifier(n_estimators=20).fit(X, X[:, 0] > 0)\n"
        "print('ok')\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and "ok" in done.stdout, done.stderr[-500:]
