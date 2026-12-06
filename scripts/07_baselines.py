"""T07: baseline elastic-net logistic regression and XGBoost (nested CV, training split).

Run from the repo root:
    python scripts/07_baselines.py --quick   # ~2-4 min smoke run (3 search draws, 2 sets)
    python scripts/07_baselines.py           # full run (15 search draws, 3 sets), ~20-40 min

Writes reports/models/{results,comparisons,chosen_params}.csv and the out-of-fold
predictions to data/processed/oof_predictions.csv (participant-level, git-ignored).
The test set is not used.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from t2d import config, models  # noqa: E402
from t2d.data import train_frame  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    n_iter, sets = (3, ("clinical", "all")) if args.quick else (
        15, ("clinical", "clinical+lifestyle", "all"))
    out = config.ROOT / "reports" / ("models_quick" if args.quick else "models")
    out.mkdir(parents=True, exist_ok=True)

    res = models.run_all(train_frame(), n_iter=n_iter, sets=sets)
    for name in ("results", "comparisons", "chosen_params"):
        res[name].to_csv(out / f"{name}.csv", index=False)
    oof_name = "oof_predictions_quick.csv" if args.quick else "oof_predictions.csv"
    res["oof_predictions"].to_csv(config.PROCESSED / oof_name, index=False)

    cols = ["analysis", "model", "feature_set", "auc", "auc_ci_low", "auc_ci_high",
            "pr_auc", "brier", "cal_slope"]
    print("\n", res["results"][cols].round(3).to_string(index=False))
    print("\n", res["comparisons"].round(3).to_string(index=False))
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
