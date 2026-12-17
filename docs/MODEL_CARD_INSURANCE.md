# Model Card – Insurance Premium Pricing (regression)

Companion to [`DATA_CARD.md`](DATA_CARD.md) and the project [`README`](../README.md#3-results). Numbers below are read directly from the deployed artifact's metadata (`models/registry.json`, `/monitor/meta/insurance`), not estimated.

## 1. Model details

| | |
|---|---|
| Champion algorithm | XGBoost (log target, tuned) |
| Model version (deployed) | `20261217T061650Z` |
| Task | Point prediction of annual premium (Rs) with an 80% uncertainty interval - **prediction, not time-series forecasting** |
| Baseline compared against | Linear regression (raw target) |
| Candidates compared | Linear regression (raw & log target), XGBoost (raw & log target), XGBoost log-target tuned via BayesSearchCV |
| Segment | Health plans only (`plan_type == "Health"`) |
| Uncertainty method | Conformal prediction interval (Mondrian CQR), target 80% coverage |
| Tuned hyperparameters | `max_depth=4, n_estimators=739, learning_rate=0.02, subsample=1.0, colsample_bytree=0.5, min_child_weight=24, reg_lambda=0.01` - these are the champion's own, not a different candidate's |
| Training window | 2023-11-01 to 2026-01-31 |
| Evaluation windows | Validation vs. test (Aug-Oct 2026, the drift period) |

## 2. Intended use

- **In scope:** premium quote estimation for Health plans, as decision support for pricing/underwriting conversations - shown with an 80% error range so a reader can see how much uncertainty surrounds any single quote.
- **Out of scope / not intended for:** a legally binding quote; a substitute for actuarial sign-off; plan types other than Health (the model was trained and evaluated on Health policies only); monthly or periodic premium *forecasting* (a separate SQL view exists for that; this model answers "what should this person's premium be," not "what will total written premium look like next month").

**Ethical note, stated directly:** unlike the loan model (which excludes gender and marital status entirely), this model **does** use `pre_existing_condition` as a feature - a legitimate actuarial pricing factor for health insurance, but a materially different stance from the loan module's. Its importance is small (0.004, the least influential feature used) but it is used, and that is disclosed here rather than left implicit.

## 3. Training & evaluation data

Synthetic dataset seeded from public Kaggle sources (see `DATA_CARD.md`) - not real customer or employer data. 20,133 raw rows -> 19,700 unique policies after cleaning; Health segment only for this model. Time-based split, same drift window as the loan model.

## 4. Quantitative performance (deployed version)

| Metric | Validation | Test (Aug-Oct 2026) |
|---|---|---|
| RMSE (Rs) | 6,521 | 8,382 |
| MAE (Rs) | - | 3,260 |
| R² | 0.853 | 0.825 |
| Linear baseline RMSE (Rs) | - | 11,026 |
| Linear baseline R² | - | 0.696 |
| Improvement over linear baseline | - | **24.0%** lower RMSE |

The validation-to-test gap (RMSE 6,521 -> 8,382) is a real generalization effect on the drift window, not a bug - reported the same way the README reports it for an earlier retrain of this model.

**Top feature importances:** smoker status (0.47, by far the dominant driver), age (0.33), sum assured (0.11), tenure (0.07), children (0.07) - smoker status alone accounts for nearly half the model's total importance, matching known health-insurance pricing drivers.

## 5. Interval calibration (this model's analogue to probability calibration)

| Metric | Value |
|---|---|
| Target coverage | 80% |
| Actual coverage, test set | 81.5% (95% CI 79.0%-83.8%, Wilson score) |
| Median interval width, relative to the point estimate | 64% |
| Coverage for smokers | **73.3%** - under target |
| Coverage for non-smokers | 83.9% - slightly over target |

**By predicted-premium decile:**

| Decile | Predicted premium mid (Rs) | Coverage | n |
|---|---|---|---|
| 1 | 2,665 | 87.4% | 103 |
| 2 | 4,301 | 88.2% | 102 |
| 3 | 5,576 | 94.1% | 102 |
| 4 | 6,944 | 85.3% | 102 |
| 5 | 8,450 | 77.5% | 102 |
| 6 | 9,854 | 81.4% | 102 |
| 7 | 11,733 | **68.6%** | 102 |
| 8 | 14,512 | 80.4% | 102 |
| 9 | 24,537 | 78.4% | 102 |
| 10 | 57,310 | 73.8% | 103 |

Overall coverage sits right on target (81.5% vs. 80%), but that average hides two real soft spots: **smokers are under-covered** (73.3%, meaning the 80% interval misses more often than it should for exactly the group with the widest premium spread and the most money at stake), and the **mid/upper premium range (decile 7, ~Rs 11,700) is the single weakest point** at 68.6% coverage. Both are reported here rather than smoothed over by the headline number.

## 6. Segment-level performance

Quartile bands, test window.

**By age:**

| Segment | n | RMSE (Rs) | R² | Interval coverage |
|---|---|---|---|---|
| 18-28 | 288 | 5,254 | 0.896 | 88.9% |
| 28-34 | 254 | 7,339 | 0.823 | 85.0% |
| 34-40 | 226 | 6,514 | 0.877 | 76.6% |
| 40-62 | 253 | **12,664** | **0.721** | **73.9%** |

**The single clearest limitation in this card:** the oldest age band (40-62) is both the least accurate (R² drops to 0.721, RMSE nearly doubles versus the youngest band) and the least well-calibrated (73.9% coverage versus the 80% target). Any use of this model for older policyholders should carry that caveat explicitly.

**By BMI:**

| Segment | n | RMSE (Rs) | R² | Interval coverage |
|---|---|---|---|---|
| 15-22 | 263 | 6,416 | 0.720 | 81.4% |
| 22-25 | 248 | 5,966 | 0.808 | 78.6% |
| 25-28 | 257 | 9,846 | 0.806 | 80.2% |
| 28-46 | 251 | 10,372 | 0.851 | 86.1% |

No single BMI band is badly broken; accuracy (R²) and error scale together with BMI in a way that is consistent with genuine variance in how premiums respond at higher BMI, not a modeling artifact.

## 7. Monitoring, champion-challenger & retraining

- **Scheduled check:** same cadence as the loan model - drift every 24h, gated retrain every 30 days (`src/lia/scheduler.py`).
- **Promotion rule:** a retrained challenger replaces the champion only if its RMSE beats the champion's by at least 2% on the most recent 4-month holdout - a deliberately conservative bar so the champion isn't swapped over noise. This was demonstrated directly in this project's own history: a challenger with RMSE 7,719 against a champion's 7,825 (a ~1.3% improvement) was correctly **rejected** for falling short of the 2% bar.
- **Real-label monitoring:** realized RMSE and R² are tracked month by month against actual billed premiums via `/monitor/performance-trend/insurance`, surfaced in the dashboard's Monitoring tab - the regression analogue of the loan model's real-label AUC/MCC tracking.

## 8. Limitations

1. **Synthetic data.** Seeded from public sources (see `DATA_CARD.md`) - not real customer or employer data.
2. **Weakest for older policyholders.** The 40-62 age band has the lowest R² (0.721) and the worst interval coverage (73.9%) of any segment reported.
3. **Interval width is itself wide** (median 64% of the point estimate) - the model reports genuine uncertainty rather than false precision, but a wide interval is a real usability trade-off for anyone expecting a tight quote.
4. **Smokers are under-covered** by the uncertainty interval (73.3% vs. an 80% target) - precisely the segment with the most premium variance and the most at stake.
5. This is a Health-segment, point-prediction model; it says nothing about other plan types or about monthly/periodic premium forecasting.
