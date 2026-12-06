"""Tests for the T07 baseline models (nested CV) on synthetic data."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scipy.stats import randint  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

from t2d import models  # noqa: E402
from test_preprocess import df  # noqa: E402,F401  (fixture)


def _tree_spec():   # stand-in for XGBoost so the test needs no extra package
    return (HistGradientBoostingClassifier(random_state=0),
            {"model__max_depth": randint(2, 4)}, "tree")


def test_calibration_of_perfectly_calibrated_predictions():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.99, 20000)
    y = (rng.random(20000) < p).astype(int)
    slope, intercept = models.calibration(y, p)
    assert slope == pytest.approx(1, abs=0.1) and intercept == pytest.approx(0, abs=0.1)


def test_paired_diff_of_identical_predictions_is_zero():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    p = rng.random(500)
    d = models.paired_diff(y, p, p, n_boot=50)
    assert d["diff"] == 0 and not d["excludes_zero"]


def test_run_all_small(df):  # noqa: F811
    df["chk_diagnosed_diabetes"] = np.where(np.arange(len(df)) % 10 == 0, 1, 0)
    res = models.run_all(df, specs={"logistic (elastic net)": models.logistic_spec,
                                    "tree": _tree_spec},
                         n_iter=2, sets=("clinical", "all"), log=lambda *a: None)
    r = res["results"]
    assert len(r) == 2 * 2 * 2                       # analyses x models x sets
    assert r["auc"].between(0, 1).all()
    oof = res["oof_predictions"]
    assert not oof.duplicated(["analysis", "model", "feature_set", "SEQN"]).any()
    assert len(res["comparisons"]) == 2 * (2 * 1 + 1 * 2)
