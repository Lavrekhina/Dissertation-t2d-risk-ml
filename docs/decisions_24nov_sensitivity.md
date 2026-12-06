# Supervisor decisions (24 Nov 2026) and sensitivity checks

Run: `python scripts/06b_sensitivity_checks.py` (about 2 min). It uses the training split only (5-fold CV, out-of-fold predictions), so the test set is untouched. Results are in `reports/sensitivity/`. AUC differences between models on the same people come with paired bootstrap 95% CIs (1,000 resamples).

## Decisions

| # | Topic | Alex's decision | Status |
|---|---|---|---|
| 1 | People without a reliable day-1 recall | Check whether including them changes the results; if not, keep the exclusion and report the check | **Checked (S1): no change, exclusion kept** |
| 6 | Implausible energy reports | Check what happens if they are dropped, especially whether specific foods are missing | **Checked (S6): no change, masking kept** |
| 3 | LDL and triglycerides | Removed. Report that they are contained in total cholesterol | Done. Total cholesterol (LBXTC) is the lipid feature alongside HDL |
| 4 | Family history of diabetes | Not used, because it is not in the newest cycle (2021–2023) | Done. Report it as a limitation |
| 5 | Excluding diagnosed diabetes | Do it | **Done (S5): important result, see below** |
| 2 | Pooled weights scaled by years (0.62 / 0.38) | Fine | Done (`wt_*_pooled`) |

**Text for the report (decision 3):** "LDL cholesterol and triglycerides were measured only in the morning fasting subsample (58–61% missing) and were not used. Total cholesterol, measured in all participants, already contains them: by the Friedewald relation, total cholesterol ≈ LDL + HDL + triglycerides/5. With HDL also included, the model therefore has access to the combined non-HDL lipid load."

**Text for the report (decision 4):** "Family history of diabetes (MCQ300C), a strong predictor in established risk scores, was asked in 2017–2020 but not in 2021–2023, so it could not be used in the pooled models or in the temporal validation. This weakens the clinical baseline relative to tools such as the ADA risk test and FINDRISC."

## S1 – Including people without a reliable dietary recall

Adding the 1,505 training-set people without a reliable recall changes AUC by **at most +0.003**, and every confidence interval includes 0. This was tested on the clinical and clinical + lifestyle sets; the diet set is not possible for them.

| Feature set | Model | Main cohort (n = 9,484) | Expanded, same people | Difference (95% CI) | Expanded, only the added people |
|---|---|---|---|---|---|
| clinical | logistic | 0.838 | 0.839 | +0.001 (−0.000 to 0.002) | 0.834 |
| clinical | gradient boosting | 0.823 | 0.824 | +0.001 (−0.005 to 0.006) | 0.814 |
| clinical + lifestyle | logistic | 0.839 | 0.840 | +0.001 (−0.000 to 0.002) | 0.836 |
| clinical + lifestyle | gradient boosting | 0.828 | 0.831 | +0.003 (−0.002 to 0.009) | 0.830 |

The people without a recall are similar to the main cohort: prevalence 14.9% vs 13.6%, median age 52 vs 55, 52% vs 53% female, 15.6% vs 15.0% diagnosed. They are more often from 2021–2023 (62% vs 39%). The models predict them about as well as everyone else (AUC 0.81–0.84).

**Conclusion:** the exclusion does not bias the results. Keep it, so the ablation compares models on the same people, and report this check.

## S6 – Implausible energy reports

These 377 training-set people (4.0%) are two different groups:

| | Under-reporters | Plausible | Over-reporters |
|---|---|---|---|
| n (% of training set) | 120 (1.3%) | 9,107 (96.0%) | 257 (2.7%) |
| Median energy, kcal | 551 | 1,884 | 4,370 |
| **Median foods/drinks reported (day 1)** | **7** | 15 | 19 |
| Zero caffeine | 37% | 8% | 4% |
| Zero alcohol | 90% | 73% | 56% |
| Only one recall day | 27% | 12% | 23% |
| Male | 72% | 46% | 75% |
| Median age | 57 | 55 | 45 |
| **Diabetes prevalence** | **25.0%** | 13.5% | 13.2% |

**Specific foods (Alex's question):** under-reporters list about half as many foods and drinks (7 vs 15). Their recalls are incomplete, with whole items left out: 37% report no caffeine, against 8% of plausible reporters. Over-reporters list more items. The nutrient totals file used here (DR1TOT) has no food groups, so it cannot show *which* foods are missing. That needs the individual-foods files (DR1IFF), which I can add if Alex wants it.

**Effect on the models** (gain = AUC of all features minus clinical only):

| Handling | Model | n | Clinical | All | Gain (95% CI) |
|---|---|---|---|---|---|
| Mask diet values (main) | logistic | 9,484 | 0.838 | 0.843 | +0.005 (0.001 to 0.008) |
| Mask diet values (main) | gradient boosting | 9,484 | 0.823 | 0.835 | +0.012 (0.005 to 0.018) |
| Drop these people | logistic | 9,107 | 0.839 | 0.845 | +0.006 (0.002 to 0.010) |
| Drop these people | gradient boosting | 9,107 | 0.821 | 0.833 | +0.011 (0.005 to 0.018) |
| Keep raw values | logistic | 9,484 | 0.838 | 0.843 | +0.005 (0.001 to 0.008) |
| Keep raw values | gradient boosting | 9,484 | 0.823 | 0.834 | +0.010 (0.004 to 0.017) |

**Conclusion:** all three handlings give the same result. Keep masking as the main approach, because dropping these people would remove a group whose diabetes prevalence is twice the average (25%). That group probably includes diagnosed people who restrict their diet or under-report it.

## S5 – Excluding diagnosed diabetes (predicting undiagnosed diabetes)

This leaves 8,066 training-set people with 292 undiagnosed cases (3.6%).

| Analysis | Model | Clinical | + lifestyle | All | Gain from lifestyle + diet (95% CI) |
|---|---|---|---|---|---|
| Main (all participants) | logistic | 0.838 | 0.839 | 0.843 | **+0.005 (0.001 to 0.008)** |
| Main (all participants) | gradient boosting | 0.823 | 0.828 | 0.835 | **+0.012 (0.005 to 0.018)** |
| Excluding diagnosed | logistic | 0.816 | 0.814 | 0.807 | **−0.009 (−0.017 to −0.001)** |
| Excluding diagnosed | gradient boosting | 0.786 | 0.776 | 0.784 | **−0.002 (−0.020 to 0.019)** |

PR-AUC excluding diagnosed is 0.13 (logistic, clinical) against a prevalence of 0.036, so the model still finds undiagnosed cases at about 3.6 times the rate of chance.

**Conclusion, and the key finding so far:** in the main analysis, lifestyle and diet add a small but significant amount (+0.005 to +0.012 AUC). **That gain disappears, or turns slightly negative, once people who already know they have diabetes are excluded.** The small gain in the main analysis therefore most likely reflects how diagnosed people have *changed* their diet and activity (EDA §5), not diet as a risk factor. For RQ1, the honest answer is that diet and lifestyle add no predictive value for **undiagnosed** diabetes beyond clinical measures. For RQ2, SHAP rankings of diet and lifestyle should be reported for both analyses. This finding needs tuned models and CIs (T07–T12) before it is final.
