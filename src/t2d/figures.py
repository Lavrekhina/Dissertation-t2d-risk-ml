"""Presentation figures (T08) from the T07 out-of-fold predictions.

All figures use the training-set nested-CV predictions (test set untouched).
Slide-ready: 16:9-friendly sizes, large text, colour-blind-safe pair
(blue = logistic regression, orange = XGBoost) with line style / marker as a
second encoding, so no figure relies on colour alone.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

MODEL_COLOUR = {"logistic (elastic net)": "#257de0", "xgboost": "#f47230"}
MODEL_LABEL = {"logistic (elastic net)": "Logistic regression", "xgboost": "XGBoost"}
SET_LABEL = {"clinical": "Clinical", "clinical+lifestyle": "+ Lifestyle", "all": "+ Diet (all)"}
ANALYSIS_TITLE = {"main": "All participants",
                  "undiagnosed only": "Undiagnosed diabetes only"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13,
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "savefig.dpi": 200, "savefig.bbox": "tight",
    "figure.facecolor": "white",
})


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _counts(oof: pd.DataFrame, analysis: str) -> str:
    d = oof[(oof["analysis"] == analysis)].drop_duplicates("SEQN")
    return f"n = {len(d):,}, cases = {int(d['y'].sum()):,} ({d['y'].mean():.1%})"


# --------------------------------------------------------------------------
# 1. ROC curves
# --------------------------------------------------------------------------
def roc_figure(oof: pd.DataFrame, results: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.3), sharey=True)
    for ax, analysis in zip(axes, ANALYSIS_TITLE):
        ax.plot([0, 1], [0, 1], color=TEXT2, lw=1, ls=":", zorder=1)
        for model, colour in MODEL_COLOUR.items():
            for s, ls in [("clinical", "--"), ("all", "-")]:
                d = oof[(oof.analysis == analysis) & (oof.model == model) & (oof.feature_set == s)]
                fpr, tpr, _ = roc_curve(d["y"], d["p"])
                auc = results.query("analysis == @analysis and model == @model "
                                    "and feature_set == @s")["auc"].iloc[0]
                ax.plot(fpr, tpr, color=colour, ls=ls, lw=2.2,
                        label=f"{MODEL_LABEL[model]}, "
                              f"{'clinical only' if s == 'clinical' else 'all features'}"
                              f"  (AUC {auc:.3f})")
        ax.set_title(f"{ANALYSIS_TITLE[analysis]}\n", loc="left", fontweight="bold")
        ax.text(0, 1.02, _counts(oof, analysis), transform=ax.transAxes, color=TEXT2, fontsize=13)
        ax.set_xlabel("False positive rate (1 − specificity)")
        ax.set_xlim(0, 1), ax.set_ylim(0, 1.01)
        ax.set_aspect("equal")
        ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none",
                  framealpha=0.92, handlelength=2.6)
    axes[0].set_ylabel("True positive rate (sensitivity)")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.84, bottom=0.11, wspace=0.12)
    fig.suptitle("Discrimination: logistic regression matches XGBoost",
                 x=0.03, ha="left", fontsize=19, fontweight="bold", y=0.99)
    return _save(fig, path)


# --------------------------------------------------------------------------
# 2. Ablation: AUC gain over the clinical-only model
# --------------------------------------------------------------------------
def ablation_figure(comparisons: pd.DataFrame, path: Path) -> Path:
    c = comparisons[comparisons["comparison"].str.endswith("vs clinical")].copy()
    c["step"] = c["feature_set"].map({"clinical+lifestyle": "+ Lifestyle",
                                      "all": "+ Lifestyle + diet"})
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), sharex=True)
    steps = ["+ Lifestyle", "+ Lifestyle + diet"]
    lo = min(c["ci_low"].min(), -0.02) - 0.004
    hi = max(c["ci_high"].max(), 0.012) + 0.004
    for ax, analysis in zip(axes, ANALYSIS_TITLE):
        d = c[c.analysis == analysis]
        ax.axvline(0, color=TEXT, lw=1.2, zorder=1)
        for j, (model, colour) in enumerate(MODEL_COLOUR.items()):
            for i, step in enumerate(steps):
                r = d[(d.model == model) & (d.step == step)].iloc[0]
                y = i + (0.16 if j == 0 else -0.16)
                ax.plot([r.ci_low, r.ci_high], [y, y], color=colour, lw=2.5,
                        solid_capstyle="round", zorder=2)
                ax.plot(r["diff"], y, marker="o" if j == 0 else "s", ms=10, color=colour,
                        mec="white", mew=2, zorder=3, ls="none",
                        label=MODEL_LABEL[model] if i == 0 else None)
                ax.text(r.ci_high + 0.0012, y, f"{r['diff']:+.3f}", va="center",
                        fontsize=13, color=TEXT)
        ax.set_yticks(range(len(steps)), steps)
        ax.set_ylim(-0.6, len(steps) - 0.4)
        ax.invert_yaxis()
        ax.set_xlim(lo, hi)
        ax.grid(axis="y", visible=False)
        ax.set_title(ANALYSIS_TITLE[analysis], loc="left", fontweight="bold")
        ax.set_xlabel("Change in AUC vs clinical-only model (95% CI)")
    axes[0].legend(loc="lower left", frameon=False)
    fig.suptitle("Diet adds a little overall, and nothing for undiagnosed diabetes",
                 x=0.02, ha="left", fontsize=19, fontweight="bold", y=0.99)
    fig.text(0.02, 0.02, "Paired bootstrap (1,000 resamples) of out-of-fold predictions, "
             "nested 5-fold CV on the training set. Intervals crossing 0 = no evidence of a gain.",
             color=TEXT2, fontsize=12)
    fig.subplots_adjust(left=0.13, right=0.97, top=0.80, bottom=0.22, wspace=0.32)
    return _save(fig, path)


# --------------------------------------------------------------------------
# 3. AUC of every model (dot + 95% CI)
# --------------------------------------------------------------------------
def auc_figure(results: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    sets = list(SET_LABEL)
    for ax, analysis in zip(axes, ANALYSIS_TITLE):
        d = results[results.analysis == analysis]
        for j, (model, colour) in enumerate(MODEL_COLOUR.items()):
            for i, s in enumerate(sets):
                r = d[(d.model == model) & (d.feature_set == s)].iloc[0]
                x = i + (-0.13 if j == 0 else 0.13)
                ax.plot([x, x], [r.auc_ci_low, r.auc_ci_high], color=colour, lw=2.5,
                        solid_capstyle="round")
                ax.plot(x, r.auc, marker="o" if j == 0 else "s", ms=10, color=colour,
                        mec="white", mew=2, ls="none", label=MODEL_LABEL[model] if i == 0 else None)
                ax.text(x, r.auc_ci_high + 0.002, f"{r.auc:.3f}", ha="center",
                        va="bottom", fontsize=12)
        ax.set_xticks(range(len(sets)), [SET_LABEL[s] for s in sets])
        ax.set_xlim(-0.5, len(sets) - 0.5)
        ax.grid(axis="x", visible=False)
        ax.set_title(ANALYSIS_TITLE[analysis], loc="left", fontweight="bold")
        ax.set_ylim(d["auc_ci_low"].min() - 0.01, d["auc_ci_high"].max() + 0.012)
    axes[0].set_ylabel("AUC (95% CI)")
    axes[0].legend(loc="lower right", frameon=False)
    fig.suptitle("AUC by feature set (nested 5-fold CV, training set; "
                 "note the different y-scales)",
                 x=0.02, ha="left", fontsize=19, fontweight="bold", y=0.99)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.80, bottom=0.11, wspace=0.15)
    return _save(fig, path)


# --------------------------------------------------------------------------
# 4. Calibration (deciles of predicted risk)
# --------------------------------------------------------------------------
def calibration_figure(oof: pd.DataFrame, results: pd.DataFrame, path: Path,
                       feature_set: str = "all") -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.3))
    for ax, analysis in zip(axes, ANALYSIS_TITLE):
        sub = oof[(oof.analysis == analysis) & (oof.feature_set == feature_set)]
        top = 0
        for j, (model, colour) in enumerate(MODEL_COLOUR.items()):
            d = sub[sub.model == model]
            bins = pd.qcut(d["p"], 10, duplicates="drop")
            g = d.groupby(bins, observed=True).agg(pred=("p", "mean"), obs=("y", "mean"),
                                                   n=("y", "size"))
            se = np.sqrt(g.obs * (1 - g.obs) / g.n)
            slope = results.query("analysis == @analysis and model == @model and "
                                  "feature_set == @feature_set")["cal_slope"].iloc[0]
            ax.errorbar(g.pred, g.obs, yerr=1.96 * se, color=colour, lw=2,
                        marker="o" if j == 0 else "s", ms=8, mec="white", mew=1.5,
                        capsize=0, label=f"{MODEL_LABEL[model]} (slope {slope:.2f})")
            top = max(top, g.pred.max(), (g.obs + 1.96 * se).max())
        top = min(1, top * 1.08)
        ax.plot([0, top], [0, top], color=TEXT2, lw=1, ls=":", label="Perfect calibration")
        ax.set_xlim(0, top), ax.set_ylim(0, top)
        ax.set_aspect("equal")
        ax.set_title(ANALYSIS_TITLE[analysis], loc="left", fontweight="bold")
        ax.set_xlabel("Mean predicted risk (decile)")
        ax.legend(loc="upper left", frameon=False)
    axes[0].set_ylabel("Observed proportion with diabetes")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.11, wspace=0.22)
    fig.suptitle("Calibration: predicted risk matches observed risk (all features)",
                 x=0.03, ha="left", fontsize=19, fontweight="bold", y=0.99)
    return _save(fig, path)


# --------------------------------------------------------------------------
# 5. Results table for the slide
# --------------------------------------------------------------------------
def results_table(results: pd.DataFrame) -> pd.DataFrame:
    r = results.copy()
    r["Analysis"] = r["analysis"].map(ANALYSIS_TITLE)
    r["Model"] = r["model"].map(MODEL_LABEL)
    r["Features"] = r["feature_set"].map(SET_LABEL)
    r["AUC (95% CI)"] = r.apply(lambda x: f"{x.auc:.3f} ({x.auc_ci_low:.3f}–{x.auc_ci_high:.3f})",
                                axis=1)
    r["PR-AUC"] = r["pr_auc"].round(3)
    r["Base rate"] = (100 * r["observed_rate"]).round(1).astype(str) + "%"
    r["Brier"] = r["brier"].round(3)
    r["Calibration slope"] = r["cal_slope"].round(2)
    return r[["Analysis", "Model", "Features", "AUC (95% CI)", "PR-AUC", "Base rate",
              "Brier", "Calibration slope"]]


# --------------------------------------------------------------------------
# Slide-sized versions (drawn at the exact size they occupy on the slide, so
# the text is read at its real point size)
# --------------------------------------------------------------------------
def slide_roc(oof: pd.DataFrame, results: pd.DataFrame, path: Path,
              size: tuple[float, float] = (4.6, 3.7)) -> Path:
    """Main analysis only, compact legend, for the results slide."""
    with plt.rc_context({"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "legend.fontsize": 8.5}):
        fig, ax = plt.subplots(figsize=size)
        ax.plot([0, 1], [0, 1], color=TEXT2, lw=0.8, ls=":")
        for model, colour in MODEL_COLOUR.items():
            for s, ls in [("clinical", "--"), ("all", "-")]:
                d = oof[(oof.analysis == "main") & (oof.model == model) & (oof.feature_set == s)]
                fpr, tpr, _ = roc_curve(d["y"], d["p"])
                auc = results.query("analysis == 'main' and model == @model "
                                    "and feature_set == @s")["auc"].iloc[0]
                ax.plot(fpr, tpr, color=colour, ls=ls, lw=1.6,
                        label=f"{MODEL_LABEL[model]}, "
                              f"{'clinical' if s == 'clinical' else 'all features'} ({auc:.3f})")
        ax.set_xlim(0, 1), ax.set_ylim(0, 1.01)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title("ROC, all participants (AUC)", loc="left", fontsize=10.5,
                     fontweight="bold")
        ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none",
                  framealpha=0.92, handlelength=2.2)
        fig.subplots_adjust(left=0.14, right=0.97, top=0.91, bottom=0.13)
        return _save(fig, path)


def slide_ablation(comparisons: pd.DataFrame, path: Path,
                   size: tuple[float, float] = (9.0, 3.4)) -> Path:
    """Ablation gain without figure title or footnote (the slide carries them)."""
    c = comparisons[comparisons["comparison"].str.endswith("vs clinical")].copy()
    c["step"] = c["feature_set"].map({"clinical+lifestyle": "+ Lifestyle",
                                      "all": "+ Lifestyle + diet"})
    steps = ["+ Lifestyle", "+ Lifestyle + diet"]
    lo, hi = min(c["ci_low"].min(), -0.02) - 0.003, max(c["ci_high"].max(), 0.012) + 0.006
    with plt.rc_context({"font.size": 11, "axes.labelsize": 10.5, "xtick.labelsize": 9.5,
                         "ytick.labelsize": 10.5, "legend.fontsize": 10}):
        fig, axes = plt.subplots(1, 2, figsize=size, sharex=True)
        for ax, analysis in zip(axes, ANALYSIS_TITLE):
            d = c[c.analysis == analysis]
            ax.axvline(0, color=TEXT, lw=1, zorder=1)
            for j, (model, colour) in enumerate(MODEL_COLOUR.items()):
                for i, step in enumerate(steps):
                    r = d[(d.model == model) & (d.step == step)].iloc[0]
                    y = i + (0.16 if j == 0 else -0.16)
                    ax.plot([r.ci_low, r.ci_high], [y, y], color=colour, lw=2.2,
                            solid_capstyle="round", zorder=2)
                    ax.plot(r["diff"], y, marker="o" if j == 0 else "s", ms=8, color=colour,
                            mec="white", mew=1.5, ls="none", zorder=3,
                            label=MODEL_LABEL[model] if i == 0 else None)
                    ax.text(r.ci_high + 0.001, y, f"{r['diff']:+.3f}", va="center",
                            fontsize=9.5, color=TEXT)
            ax.set_yticks(range(len(steps)), steps)
            ax.set_ylim(-0.6, len(steps) - 0.4)
            ax.invert_yaxis()
            ax.set_xlim(lo, hi)
            ax.grid(axis="y", visible=False)
            ax.set_title(ANALYSIS_TITLE[analysis], loc="left", fontsize=11.5, fontweight="bold")
            ax.set_xlabel("Change in AUC vs clinical-only (95% CI)")
        axes[0].legend(loc="upper left", frameon=False)
        fig.subplots_adjust(left=0.15, right=0.98, top=0.90, bottom=0.17, wspace=0.42)
        return _save(fig, path)


def slide_calibration(oof: pd.DataFrame, results: pd.DataFrame, path: Path,
                      size: tuple[float, float] = (4.6, 3.7), feature_set: str = "all") -> Path:
    """Calibration by decile, all participants, for the results slide."""
    sub = oof[(oof.analysis == "main") & (oof.feature_set == feature_set)]
    with plt.rc_context({"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "legend.fontsize": 8.5}):
        fig, ax = plt.subplots(figsize=size)
        top = 0
        for j, (model, colour) in enumerate(MODEL_COLOUR.items()):
            d = sub[sub.model == model]
            g = d.groupby(pd.qcut(d["p"], 10, duplicates="drop"), observed=True).agg(
                pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
            se = np.sqrt(g.obs * (1 - g.obs) / g.n)
            slope = results.query("analysis == 'main' and model == @model and "
                                  "feature_set == @feature_set")["cal_slope"].iloc[0]
            ax.errorbar(g.pred, g.obs, yerr=1.96 * se, color=colour, lw=1.6,
                        marker="o" if j == 0 else "s", ms=5.5, mec="white", mew=1,
                        capsize=0, label=f"{MODEL_LABEL[model]} (slope {slope:.2f})")
            top = max(top, g.pred.max(), (g.obs + 1.96 * se).max())
        top = min(1, top * 1.06)
        ax.plot([0, top], [0, top], color=TEXT2, lw=0.8, ls=":", label="Perfect calibration")
        ax.set_xlim(0, top), ax.set_ylim(0, top)
        ax.set_xlabel("Mean predicted risk (decile)")
        ax.set_ylabel("Observed proportion with diabetes")
        ax.set_title("Calibration, all participants, all features", loc="left",
                     fontsize=10.5, fontweight="bold")
        ax.legend(loc="upper left", frameon=False)
        fig.subplots_adjust(left=0.15, right=0.97, top=0.91, bottom=0.13)
        return _save(fig, path)
