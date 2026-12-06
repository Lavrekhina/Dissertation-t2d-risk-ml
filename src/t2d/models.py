"""Baseline models (T07): elastic-net logistic regression and XGBoost.

Evaluation is NESTED cross-validation on the TRAINING split only:
  outer 5-fold CV  -> out-of-fold (OOF) predictions used for every metric
  inner 3-fold CV  -> RandomizedSearchCV picks hyperparameters inside each outer fold
so tuning never sees the fold it is scored on. Preprocessing (T06) is part of the
pipeline and is refitted in every inner and outer fold. The test set is not used.
"""
from __future__ import annotations

import time
import warnings
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from . import config, preprocess

import sklearn

# scikit-learn 1.8 deprecated `penalty`: elastic net is then set by l1_ratio alone,
# and "no penalty" by C=inf. Support both old and new versions.
_SK18 = tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 8)


def _elasticnet_lr(**kw) -> LogisticRegression:
    if not _SK18:
        kw["penalty"] = "elasticnet"
    return LogisticRegression(**kw)


def _unpenalised_lr() -> LogisticRegression:
    return LogisticRegression(C=np.inf) if _SK18 else LogisticRegression(penalty=None)

Y = "diabetes"
OUTER, INNER = 5, 3
N_BOOT = 1000


# --------------------------------------------------------------------------
# Model specifications
# --------------------------------------------------------------------------
def logistic_spec():
    model = _elasticnet_lr(solver="saga", max_iter=3000, tol=1e-3, l1_ratio=0.5,
                           random_state=config.SEED)
    space = {"model__C": loguniform(1e-3, 10), "model__l1_ratio": uniform(0, 1)}
    return model, space, "linear"


def xgboost_spec():
    from xgboost import XGBClassifier
    model = XGBClassifier(objective="binary:logistic", eval_metric="logloss",
                          tree_method="hist", n_jobs=1, random_state=config.SEED)
    space = {"model__n_estimators": randint(100, 600),
             "model__max_depth": randint(2, 7),
             "model__learning_rate": loguniform(0.01, 0.2),
             "model__subsample": uniform(0.6, 0.4),
             "model__colsample_bytree": uniform(0.5, 0.5),
             "model__min_child_weight": loguniform(1, 50),
             "model__reg_lambda": loguniform(0.1, 20)}
    return model, space, "tree"


SPECS: dict[str, Callable] = {"logistic (elastic net)": logistic_spec,
                              "xgboost": xgboost_spec}


# --------------------------------------------------------------------------
# Nested CV
# --------------------------------------------------------------------------
def nested_oof(df: pd.DataFrame, features: list[str], spec: Callable, n_iter: int = 15,
               seed: int = config.SEED, n_jobs: int = -1) -> tuple[np.ndarray, list[dict]]:
    """OOF probabilities from nested CV, plus the chosen parameters per outer fold."""
    model, space, flavour = spec()
    X = preprocess.prepare_X(df, features)
    y = df[Y].to_numpy()
    oof = np.empty(len(df))
    chosen = []
    outer = StratifiedKFold(OUTER, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(outer.split(X, y)):
        pipe = preprocess.make_pipeline(model, features, flavour, "median")
        search = RandomizedSearchCV(
            pipe, space, n_iter=n_iter, scoring="roc_auc", n_jobs=n_jobs, refit=True,
            cv=StratifiedKFold(INNER, shuffle=True, random_state=seed + k),
            random_state=seed + k)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            search.fit(X.iloc[tr], y[tr])
        oof[te] = search.predict_proba(X.iloc[te])[:, 1]
        chosen.append({"fold": k, "inner_auc": search.best_score_,
                       **{p.replace("model__", ""): v for p, v in search.best_params_.items()}})
    return oof, chosen


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def calibration(y, p) -> tuple[float, float]:
    """Calibration slope and intercept: logistic regression of y on logit(p)."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p)).reshape(-1, 1)
    lr = _unpenalised_lr().fit(lp, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def metrics(y, p) -> dict:
    slope, intercept = calibration(y, p)
    return {"auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "cal_slope": slope, "cal_intercept": intercept,
            "mean_predicted": float(np.mean(p)), "observed_rate": float(np.mean(y))}


def bootstrap_auc(y, p, n_boot: int = N_BOOT, seed: int = config.SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            vals.append(roc_auc_score(y[i], p[i]))
    return tuple(np.percentile(vals, [2.5, 97.5]))


def paired_diff(y, p_a, p_b, n_boot: int = N_BOOT, seed: int = config.SEED) -> dict:
    """AUC(a) - AUC(b) on the same people, with a paired bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            d.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": roc_auc_score(y, p_a) - roc_auc_score(y, p_b), "ci_low": lo, "ci_high": hi,
            "excludes_zero": bool(lo > 0 or hi < 0)}


# --------------------------------------------------------------------------
# Experiment grid
# --------------------------------------------------------------------------
def analyses(train: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {"main": train,
            "undiagnosed only": train[train["chk_diagnosed_diabetes"] != 1].reset_index(drop=True)}


def run_all(train: pd.DataFrame, specs: dict[str, Callable] = SPECS, n_iter: int = 15,
            sets: tuple[str, ...] = ("clinical", "clinical+lifestyle", "all"),
            log: Callable = print) -> dict[str, pd.DataFrame]:
    fsets = preprocess.feature_sets()
    res_rows, param_rows, oof_frames, diffs = [], [], [], []
    for a_name, d in analyses(train).items():
        y = d[Y].to_numpy()
        preds = {}
        for m_name, spec in specs.items():
            for s in sets:
                t0 = time.time()
                p, chosen = nested_oof(d, fsets[s], spec, n_iter=n_iter)
                preds[(m_name, s)] = p
                lo, hi = bootstrap_auc(y, p)
                res_rows.append({"analysis": a_name, "model": m_name, "feature_set": s,
                                 "n": len(d), "cases": int(y.sum()), **metrics(y, p),
                                 "auc_ci_low": lo, "auc_ci_high": hi,
                                 "minutes": round((time.time() - t0) / 60, 1)})
                param_rows += [{"analysis": a_name, "model": m_name, "feature_set": s, **c}
                               for c in chosen]
                oof_frames.append(pd.DataFrame({"SEQN": d["SEQN"], "analysis": a_name,
                                                "model": m_name, "feature_set": s,
                                                "y": y, "p": p}))
                log(f"{a_name:17s} {m_name:24s} {s:20s} AUC {res_rows[-1]['auc']:.3f} "
                    f"({lo:.3f}-{hi:.3f})  {res_rows[-1]['minutes']} min")
        # ablation: added value of lifestyle and diet, per model
        for m_name in specs:
            for s in [x for x in sets if x != "clinical"]:
                diffs.append({"analysis": a_name, "comparison": f"{s} vs clinical",
                              "model": m_name, "feature_set": s,
                              **paired_diff(y, preds[(m_name, s)], preds[(m_name, "clinical")])})
        # model comparison: each other model vs logistic, per feature set
        base = next(iter(specs))
        for m_name in list(specs)[1:]:
            for s in sets:
                diffs.append({"analysis": a_name, "comparison": f"{m_name} vs {base}",
                              "model": f"{m_name} vs {base}", "feature_set": s,
                              **paired_diff(y, preds[(m_name, s)], preds[(base, s)])})
    return {"results": pd.DataFrame(res_rows), "comparisons": pd.DataFrame(diffs),
            "chosen_params": pd.DataFrame(param_rows),
            "oof_predictions": pd.concat(oof_frames, ignore_index=True)}
