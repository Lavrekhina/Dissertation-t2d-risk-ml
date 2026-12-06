"""T08: presentation figures from the T07 results.

Run from the repo root (after scripts/07_baselines.py):  python scripts/08_figures.py
Writes reports/figures/t08_*.png and reports/models/results_table.csv.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import json  # noqa: E402

import pandas as pd  # noqa: E402

from t2d import config, figures, flow_diagram  # noqa: E402

FIG = config.ROOT / "reports" / "figures"
MOD = config.ROOT / "reports" / "models"


def main() -> None:
    oof = pd.read_csv(config.PROCESSED / "oof_predictions.csv")
    results = pd.read_csv(MOD / "results.csv")
    comparisons = pd.read_csv(MOD / "comparisons.csv")
    made = [
        figures.roc_figure(oof, results, FIG / "t08_roc.png"),
        figures.ablation_figure(comparisons, FIG / "t08_ablation_gain.png"),
        figures.auc_figure(results, FIG / "t08_auc_by_feature_set.png"),
        figures.calibration_figure(oof, results, FIG / "t08_calibration.png"),
        # slide-sized versions for the Assessment 1 deck
        figures.slide_roc(oof, results, FIG / "t08_slide_roc_main.png"),
        figures.slide_ablation(comparisons, FIG / "t08_slide_ablation.png"),
        figures.slide_calibration(oof, results, FIG / "t08_slide_calibration.png"),
        flow_diagram.draw_slide(json.loads((config.ROOT / "reports" / "cohort_flow.json").read_text()),
                                FIG / "t08_slide_flow.png"),
    ]
    figures.results_table(results).to_csv(MOD / "results_table.csv", index=False)
    for p in made:
        print("saved", p)
    print("saved", MOD / "results_table.csv")


if __name__ == "__main__":
    main()
