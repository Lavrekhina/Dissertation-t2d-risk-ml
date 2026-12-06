"""Sensitivity analyses agreed with the supervisor (24 Nov 2026).

All on the TRAINING split only, with 5-fold CV and out-of-fold (OOF) predictions,
so the test set stays untouched.

S1  Dietary-recall exclusion: does keeping the 1,881 people without a reliable
    day-1 recall change the clinical / clinical+lifestyle models?
S6  Implausible energy reports: mask diet values (main) vs drop the rows vs keep
    raw values; and what is different about these reports.
S5  Excluding diagnosed diabetes: predicting UNDIAGNOSED diabetes, so features
    changed by a diagnosis cannot drive the results (reverse causation, EDA §5).
"""
from __future__ import annotations

import contextlib

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import config, preprocess
from .data import make_split

Y = "diabetes"
N_BOOT = 1000


def models() -> dict:
    return {"logistic": (LogisticRegression(max_iter=5000), "linear"),
            "gradient boosting": (HistGradientBoostingClassifier(random_state=config.SEED),
                                  "tree")}


def oof_predictions(df: pd.DataFrame, features: list[str], model, flavour: str,
                    seed: int = config.SEED) -> np.ndarray:
    X = preprocess.prepare_X(df, features)
    pipe = preprocess.make_pipeline(model, features, flavour, "median")
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    return cross_val_predict(pipe, X, df[Y].to_numpy(), cv=cv, method="predict_proba")[:, 1]


def boot_auc_diff(y, p_a, p_b, n_boot: int = N_BOOT, seed: int = config.SEED):
    """Paired bootstrap 95% CI for AUC(a) - AUC(b) on the same people."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        diffs.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    return roc_auc_score(y, p_a) - roc_auc_score(y, p_b), *np.percentile(diffs, [2.5, 97.5])


def _scores(y, p) -> dict:
    return {"auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "prevalence": float(np.mean(y))}


@contextlib.contextmanager
def energy_masking(on: bool):
    old = preprocess.MASK_IMPLAUSIBLE_ENERGY
    preprocess.MASK_IMPLAUSIBLE_ENERGY = on
    try:
        yield
    finally:
        preprocess.MASK_IMPLAUSIBLE_ENERGY = old


# --------------------------------------------------------------------------
# S1  dietary-recall exclusion
# --------------------------------------------------------------------------
def s1_extra_training_rows(main: pd.DataFrame, expanded: pd.DataFrame,
                           main_split: pd.Series) -> pd.DataFrame:
    """Training rows of the expanded cohort: main training rows plus a stratified
    80 % of the extra people (same seed). Main test rows are never used."""
    extra = expanded[~expanded["SEQN"].isin(main["SEQN"])].copy()
    extra_split = make_split(extra)
    train_main = expanded[expanded["SEQN"].map(main_split) == "train"]
    train_extra = extra[extra["SEQN"].map(extra_split) == "train"]
    out = pd.concat([train_main.assign(source="main cohort"),
                     train_extra.assign(source="no reliable recall")], ignore_index=True)
    return out


def s1_compare_groups(expanded_train: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, g in expanded_train.groupby("source"):
        rows.append({"group": name, "n": len(g), "cases": int(g[Y].sum()),
                     "prevalence": g[Y].mean(), "median_age": g["age"].median(),
                     "pct_female": 100 * (g["sex"] == "female").mean(),
                     "pct_2021_2023": 100 * (g["cycle"] == "2021-2023").mean(),
                     "median_bmi": g["bmi"].median(),
                     "pct_diagnosed": 100 * (g["chk_diagnosed_diabetes"] == 1).mean()})
    return pd.DataFrame(rows)


def s1_models(main_train: pd.DataFrame, expanded_train: pd.DataFrame) -> pd.DataFrame:
    """CV on the main training set vs the expanded training set. The expanded model's
    OOF predictions are also scored on the main-cohort rows only, so the two AUCs
    are computed on exactly the same people."""
    rows = []
    sets = preprocess.feature_sets()
    in_main = (expanded_train["source"] == "main cohort").to_numpy()
    for set_name in ("clinical", "clinical+lifestyle"):
        feats = sets[set_name]
        for m_name, (model, flavour) in models().items():
            p_main = oof_predictions(main_train, feats, model, flavour)
            p_exp = oof_predictions(expanded_train, feats, model, flavour)
            y_exp = expanded_train[Y].to_numpy()
            # align the main-cohort rows of the expanded run with main_train order
            exp_main = pd.Series(p_exp[in_main], index=expanded_train.loc[in_main, "SEQN"])
            p_exp_on_main = exp_main.loc[main_train["SEQN"]].to_numpy()
            d, lo, hi = boot_auc_diff(main_train[Y], p_exp_on_main, p_main)
            rows.append({
                "feature_set": set_name, "model": m_name,
                "auc_main_cohort": roc_auc_score(main_train[Y], p_main),
                "auc_expanded_all_rows": roc_auc_score(y_exp, p_exp),
                "auc_expanded_on_main_rows": roc_auc_score(main_train[Y], p_exp_on_main),
                "auc_expanded_on_extra_rows": roc_auc_score(y_exp[~in_main], p_exp[~in_main]),
                "diff_same_rows": d, "diff_ci_low": lo, "diff_ci_high": hi,
                "n_main": len(main_train), "n_expanded": len(expanded_train)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# S6  implausible energy reports
# --------------------------------------------------------------------------
def s6_describe(train: pd.DataFrame, n_foods: pd.Series | None = None) -> pd.DataFrame:
    """Under-reporters vs over-reporters vs plausible reports."""
    lo = train["sex"].map({"female": 500, "male": 800})
    d = train.assign(report=np.select(
        [train["qc_energy_implausible"] != 1, train["energy_kcal"] < lo],
        ["plausible", "under-report"], "over-report"))
    if n_foods is not None:
        d["n_foods_day1"] = d["SEQN"].map(n_foods)
    rows = []
    for name, g in d.groupby("report"):
        r = {"report": name, "n": len(g), "pct_of_train": 100 * len(g) / len(d),
             "prevalence": g[Y].mean(), "median_age": g["age"].median(),
             "pct_male": 100 * (g["sex"] == "male").mean(),
             "pct_2021_2023": 100 * (g["cycle"] == "2021-2023").mean(),
             "pct_one_recall_day": 100 * (g["diet_recall_days"] == 1).mean(),
             "median_energy_kcal": g["energy_kcal"].median()}
        if n_foods is not None:
            r["median_foods_reported_day1"] = g["n_foods_day1"].median()
        for f in ["alcohol_g", "caffeine"]:
            r[f"pct_zero_{f}"] = 100 * (g[f] == 0).mean()
        for f in ["carbohydrate", "total_sugars", "protein", "fibre", "sodium"]:
            r[f"median_{f}"] = g[f].median()
        rows.append(r)
    return pd.DataFrame(rows)


def s6_models(train: pd.DataFrame) -> pd.DataFrame:
    """Diet's added value (all - clinical AUC) under three handlings."""
    rows = []
    sets = preprocess.feature_sets()
    variants = {
        "mask diet values (main)": (train, True),
        "drop implausible rows": (train[train["qc_energy_implausible"] != 1].reset_index(drop=True), True),
        "keep raw values": (train, False),
    }
    for v_name, (d, mask) in variants.items():
        for m_name, (model, flavour) in models().items():
            with energy_masking(mask):
                p_all = oof_predictions(d, sets["all"], model, flavour)
                p_cli = oof_predictions(d, sets["clinical"], model, flavour)
            diff, lo, hi = boot_auc_diff(d[Y], p_all, p_cli)
            rows.append({"handling": v_name, "model": m_name, "n": len(d),
                         "auc_clinical": roc_auc_score(d[Y], p_cli),
                         "auc_all": roc_auc_score(d[Y], p_all),
                         "diet_lifestyle_gain": diff, "gain_ci_low": lo, "gain_ci_high": hi})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# S5  excluding diagnosed diabetes
# --------------------------------------------------------------------------
def s5_models(train: pd.DataFrame) -> pd.DataFrame:
    """Main analysis vs undiagnosed-only, for each ablation set."""
    sub = train[train["chk_diagnosed_diabetes"] != 1].reset_index(drop=True)
    rows = []
    sets = preprocess.feature_sets()
    for a_name, d in [("main (all participants)", train), ("excluding diagnosed", sub)]:
        for m_name, (model, flavour) in models().items():
            preds = {s: oof_predictions(d, sets[s], model, flavour) for s in sets}
            gain, lo, hi = boot_auc_diff(d[Y], preds["all"], preds["clinical"])
            for s, p in preds.items():
                rows.append({"analysis": a_name, "model": m_name, "feature_set": s,
                             "n": len(d), "cases": int(d[Y].sum()), **_scores(d[Y], p),
                             "gain_all_vs_clinical": gain if s == "all" else np.nan,
                             "gain_ci_low": lo if s == "all" else np.nan,
                             "gain_ci_high": hi if s == "all" else np.nan})
    return pd.DataFrame(rows)
