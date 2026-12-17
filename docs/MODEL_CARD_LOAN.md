# Model Card – Loan Eligibility (classification)

Companion to [`DATA_CARD.md`](DATA_CARD.md) and the project [`README`](../README.md#3-results). Numbers below are read directly from the deployed artifact's metadata (`models/registry.json`, `/monitor/meta/loan`), not estimated.

## 1. Model details

| | |
|---|---|
| Champion algorithm | Logistic regression (GLM), no SMOTE |
| Model version (deployed) | `20261217T060951Z` |
| Task | Binary classification - probability of default (PD) |
| Candidates compared | Logistic regression (± SMOTE), Random forest + SMOTE, Gradient boosting + SMOTE, XGBoost (± SMOTE), XGBoost tuned via BayesSearchCV |
| Selection rule | Whichever candidate is within 2% of the best validation business value, tie-broken on validation ROC-AUC |
| Calibration | Platt scaling, fitted on validation, applied to every candidate equally |
| Decision rule in production | Dynamic, per-loan break-even PD threshold = `margin / (margin + loss)` - **not** a single fixed cutoff |
| Reference global threshold (for comparison only) | 0.30 |
| Training window | 2023-11-01 to 2026-01-31 |
| Evaluation windows | Validation: Feb-Jul 2026 · Test: Aug-Oct 2026 (the drift period - a deliberately adversarial window, not an easy one) |

**Note on hyperparameters:** `best_params` recorded with this model's metadata (`clf__colsample_bytree`, `clf__max_depth`, etc.) belong to the tuned XGBoost candidate logged for comparison during model selection, not to the champion itself - the champion is a standard scikit-learn `LogisticRegression` with no hyperparameter search of its own. This is reported plainly rather than relabelled to look tidier.

## 2. Intended use

- **In scope:** decision support for retail/personal lending eligibility screening in India (Home, Personal, Auto, Education, Business loans, Home Improvement, Medical Emergency, Debt Consolidation) - output is one of `ELIGIBLE` / `MANUAL_REVIEW` / `NOT_ELIGIBLE`, paired with SHAP reason codes explaining the decision.
- **Hard policy rules apply before the model and can override it:** FOIR (fixed-obligations-to-income) above 85%, or age above 70 at loan maturity, force `NOT_ELIGIBLE` regardless of the model's score.
- **Out of scope / not intended for:** fully automated adverse-action decisions without human review on `MANUAL_REVIEW` cases; lending products or geographies outside the training distribution; use as a substitute for fair-lending or regulatory compliance review; inferring protected attributes.
- **Fair-lending design:** gender and marital status are cleaned in the data pipeline but are **never passed to the model or accepted by the API**. Residual proxy risk is not eliminated by this alone - correlated fields such as city/region could still partially encode protected attributes - so this is named here as a known residual risk, not a solved one.

## 3. Training & evaluation data

Synthetic dataset seeded from public Kaggle sources (see `DATA_CARD.md`) - not real customer or employer data. 24,008 raw rows -> 23,400 unique applications after cleaning. Time-based split (no random shuffling) so the test window is a genuine future period relative to training.

## 4. Quantitative performance (deployed version)

| Metric | Validation | Test (Aug-Oct 2026) |
|---|---|---|
| ROC-AUC | 0.859 | 0.862 |
| PR-AUC | 0.655 | 0.722 |
| MCC (best achievable threshold) | 0.524 | 0.576 |
| MCC at the 0.30 reference threshold | - | 0.543 |
| Brier score | 0.095 | 0.112 |
| ECE | 0.011 | 0.024 |

**Business value, test window (break-even decision rule the app actually serves):**

| Rule | Net value (Rs cr) |
|---|---|
| Break-even PD per loan (production rule) | **5.00** |
| Single global threshold (0.30), for comparison | 4.25 |
| Approve every application | -0.06 |

The break-even rule beats a single flat threshold by about Rs 0.75 cr on this window - the reason the app uses a dynamic, loan-specific cutoff rather than one number for every applicant.

**Economic assumptions behind the value metric** (`config.py`): cost of funds 7.5%, margin-life factor 0.55, exposure-at-default factor 0.65. These are stated assumptions, not fitted parameters - change them and the ranking of candidates by business value can change too.

**Top feature importances:** FOIR (0.61), CIBIL score (0.59), employment type (0.57), interest rate (0.32), education (0.31) - affordability and credit history dominate, consistent with domain expectation.

## 5. Calibration

Computed on the test set (ECE 0.024, Brier 0.112 - both low, i.e. good):

| Predicted PD (bin) | Predicted rate | Observed rate | n |
|---|---|---|---|
| 0.05 | 0.043 | 0.049 | 344 |
| 0.15 | 0.146 | 0.153 | 124 |
| 0.25 | 0.249 | 0.212 | 66 |
| 0.35 | 0.345 | 0.361 | 61 |
| 0.45 | 0.447 | 0.469 | 32 |
| 0.55 | 0.543 | 0.667 | 33 |
| 0.65 | 0.641 | 0.824 | 17 |
| 0.75 | 0.746 | 0.850 | 20 |
| 0.85 | 0.851 | 0.840 | 25 |
| 0.95 | 0.941 | 1.000 | 10 |

Calibration is tight through the bulk of the distribution (predicted PD up to ~0.45). Above that, the model is mildly **under-confident** - observed default rates run higher than predicted in the 0.55-0.75 bins - but those bins carry only 17-33 applications each, so treat the tail numbers as indicative, not definitive, and re-check after the next full retrain.

## 6. Segment-level performance

Quartile bands, test window, evaluated at the 0.30 reference threshold for comparability across segments.

**By monthly income:**

| Segment (Rs) | n | Default rate | Approval rate | ROC-AUC | MCC | Value (Rs cr) |
|---|---|---|---|---|---|---|
| 9,000-18,700 | 182 | 24.7% | 69.2% | 0.931 | 0.639 | 0.48 |
| 18,700-26,450 | 178 | 21.9% | 72.5% | 0.867 | 0.525 | 0.67 |
| 26,450-40,025 | 180 | 22.2% | 73.9% | 0.839 | 0.504 | 0.73 |
| 40,025-700,000 | 180 | 23.9% | 75.6% | 0.841 | 0.530 | 2.48 |

**By loan amount:**

| Segment (Rs) | n | Default rate | Approval rate | ROC-AUC | MCC | Value (Rs cr) |
|---|---|---|---|---|---|---|
| 33,000-227,000 | 184 | 19.0% | 83.7% | 0.802 | 0.498 | 0.15 |
| 227,000-429,000 | 183 | 18.0% | 78.1% | 0.919 | 0.646 | 0.45 |
| 429,000-1,052,500 | 182 | 23.1% | 68.7% | 0.835 | 0.446 | 0.64 |
| 1,052,500-12,151,000 | 183 | 33.3% | 61.2% | 0.875 | 0.555 | 3.02 |

**Watch this one:** the largest-loan quartile carries both the highest default rate (33.3%) and the most business value (Rs 3.02 cr of the Rs 5.00 cr total) - it is where the model's calls matter most financially, and the third quartile (Rs 429K-1.05M) has the weakest MCC (0.446) of any segment reported here, despite a respectable AUC. This is the segment most worth monitoring first if real-label performance (section 7) starts to slip.

**By age:**

| Segment | n | Default rate | Approval rate | ROC-AUC | MCC | Value (Rs cr) |
|---|---|---|---|---|---|---|
| 21-24 | 200 | 22.5% | 73.0% | 0.842 | 0.535 | 0.61 |
| 24-27 | 168 | 20.2% | 72.6% | 0.913 | 0.555 | 0.79 |
| 27-32 | 192 | 26.0% | 71.4% | 0.847 | 0.517 | 1.07 |
| 32-64 | 170 | 24.7% | 75.3% | 0.858 | 0.589 | 1.77 |

No systemic blind spot by age; performance is stable across bands.

## 7. Monitoring, champion-challenger & retraining

- **Scheduled check:** every 24h for input/score drift (PSI), every 30 days for a gated retrain (`src/lia/scheduler.py`).
- **Promotion rule:** a retrained challenger replaces the champion only if its holdout AUC is not worse than the champion's by more than 0.003, **and** its business value is at least as good. Every evaluation - promoted or not - is logged to `models/registry.json` with the full champion-vs-challenger comparison, not just the outcome.
- **Real-label monitoring:** realized ROC-AUC and MCC (at the deployed threshold) are tracked month by month against actual matured outcomes via `/monitor/performance-trend/loan`, surfaced in the dashboard's Monitoring tab - this catches performance drift even between scheduled retrains, using what actually happened rather than only watching the inputs.
- **Known instability, reported honestly:** the champion has changed between retrain cycles on this same data generator (an XGBoost variant won one cycle, this GLM won another) - both inside the documented 2%-of-best-value selection band. This is exactly why champion-challenger monitoring and a registry history exist here, rather than a model frozen at first training.

## 8. Limitations

1. **Synthetic data.** The default outcome comes from a documented generator (see `DATA_CARD.md`), so these numbers measure the pipeline's soundness, not real-world credit risk.
2. The business-value metric depends on the stated economic assumptions in `config.py` (cost of funds, margin-life factor, EAD factor) - change those and candidate rankings can move.
3. Test-window metrics are measured during a known drift period (interest-rate PSI 0.15, channel-mix PSI 0.12 - both at "watch", not "alert") - a deliberately realistic stress test, not a favorable one.
4. Calibration in the top two risk deciles rests on small samples (n=17-33) - treat as indicative.
5. Excluding gender and marital status as inputs does not guarantee the absence of a correlated proxy signal through city, region or other fields - a residual fairness risk that is named here rather than assumed away.
