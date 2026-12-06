"""Sensitivity checks agreed with the supervisor on 24 Nov (S1, S5, S6).

Run from the repo root:  python scripts/06b_sensitivity_checks.py   (about 3-4 min)
Training split only; the test set is not used. Writes reports/sensitivity/*.csv.
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from t2d import config, sensitivity as S  # noqa: E402
from t2d.cohort import DIET_RECALL_STEP, build, read_xpt  # noqa: E402
from t2d.data import load_cohort, load_split, train_frame  # noqa: E402
from t2d.load import find_file  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
OUT = config.ROOT / "reports" / "sensitivity"


def number_of_foods() -> pd.Series:
    """Day-1 number of foods/beverages reported (DR1TNUMF), all cycles."""
    parts = []
    for cyc in config.CYCLES:
        d = read_xpt(find_file(cyc, "DR1TOT"))
        parts.append(d.set_index("SEQN")["DR1TNUMF"])
    return pd.concat(parts)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    main_cohort = load_cohort()
    split = load_split(main_cohort)
    train = train_frame()

    print("S1: rebuilding the cohort without the dietary-recall exclusion ...")
    expanded, _ = build(skip=(DIET_RECALL_STEP,))
    exp_train = S.s1_extra_training_rows(main_cohort, expanded, split)
    s1_groups = S.s1_compare_groups(exp_train)
    s1 = S.s1_models(train, exp_train)
    s1_groups.to_csv(OUT / "s1_recall_groups.csv", index=False)
    s1.to_csv(OUT / "s1_recall_models.csv", index=False)
    print(s1_groups.round(3).to_string(index=False), "\n")
    print(s1.round(3).to_string(index=False), "\n")

    print("S6: implausible energy reports ...")
    s6_desc = S.s6_describe(train, number_of_foods())
    s6 = S.s6_models(train)
    s6_desc.to_csv(OUT / "s6_energy_reports.csv", index=False)
    s6.to_csv(OUT / "s6_energy_models.csv", index=False)
    print(s6_desc.round(2).T.to_string(), "\n")
    print(s6.round(3).to_string(index=False), "\n")

    print("S5: excluding diagnosed diabetes ...")
    s5 = S.s5_models(train)
    s5.to_csv(OUT / "s5_undiagnosed_models.csv", index=False)
    print(s5.round(3).to_string(index=False))
    print(f"\nSaved to {OUT}")


if __name__ == "__main__":
    main()
