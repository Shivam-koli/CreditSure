# CreditSure – End to End Loan and Insurance Risk Intelligence System

### Loan Eligibility Prediction and Insurance Pricing Forecast using Gradient Boosting and XGBoost on GCP with MySQL

## 1. What is this project

One web app, two modules:

* **Loan eligibility**: decides whether an applicant is *Eligible*, needs *Manual review* or is *Not eligible*, and explains why with SHAP reason codes.
* **Insurance pricing**: predicts an individual's annual health premium with an 80% error range. This is premium **prediction**; a monthly written-premium series for forecasting is also available as a SQL view.

> **Data disclosure.** The data is a **synthetic dataset seeded from public datasets** (Kaggle). It is not real customer data and contains no employer material. See [`docs/DATA_CARD.md`](docs/DATA_CARD.md).
>
> **Model documentation.** Full model cards - intended use, segment-level performance, calibration, known limitations, monitoring policy - for each model: [`docs/MODEL_CARD_LOAN.md`](docs/MODEL_CARD_LOAN.md), [`docs/MODEL_CARD_INSURANCE.md`](docs/MODEL_CARD_INSURANCE.md).

## 2. Tech stack & architecture

* **Data & features:** MySQL feature store, SQL views (window functions)
* **Modeling:** scikit-learn / imbalanced-learn pipelines, SMOTE, BayesSearchCV, GLM, Random Forest, Gradient Boosting, XGBoost
* **Explainability:** SHAP reason codes
* **Experiment tracking:** MLflow (SQLite-backed, no extra container)
* **Serving:** FastAPI, Docker
* **Frontend:** static HTML/CSS/JS dashboard, no build step, Dark/Light/Sunset themes
* **Ops:** drift monitoring (PSI/KS), scheduled champion/challenger retrain

![CreditSure architecture](docs/images/architecture.png)

## 3. Results

Time-based split: train to Jan 2026, validate Feb-Jul 2026, test Aug-Oct 2026 (the drift period).

**Loan: fair comparison.** All models use the same features, preprocessing, split and calibration. The threshold is chosen on validation only.

| Model | Val ROC-AUC | Val MCC | Test ROC-AUC | Test MCC (val threshold) | Test value, break-even rule (Rs cr) |
|---|---|---|---|---|---|
| **Logistic regression (GLM), no SMOTE** - champion | **0.859** | **0.524** | **0.862** | **0.543** | **5.00** |
| Logistic regression (GLM) + SMOTE | 0.858 | 0.517 | 0.857 | 0.525 | 4.83 |
| XGBoost (tuned, BayesSearchCV) | 0.862 | 0.528 | 0.862 | 0.521 | 4.11 |
| Gradient boosting + SMOTE | 0.859 | 0.517 | 0.863 | 0.549 | 3.97 |
| XGBoost + SMOTE | 0.855 | 0.519 | 0.845 | 0.536 | 3.73 |
| XGBoost, no SMOTE | 0.860 | 0.525 | 0.855 | 0.481 | 3.62 |
| Random forest + SMOTE | 0.848 | 0.499 | 0.845 | 0.493 | 3.46 |

Approving every application in the test window would lose Rs 0.06 crore.

How to read the table:

* All models are within about 0.02 AUC of each other - **the GLM is a strong baseline**, not a weak one to beat for show.
* The champion rule picks whichever model is within 2% of the best validation business value, then breaks ties on validation AUC. In this retrain, only the two GLM rows land inside that 2% band (XGBoost tuned and GBM, which won the tie-break in an earlier retrain cycle, fell outside it this time) - **"Logistic regression (GLM), no SMOTE" is the honest champion**, not a runner-up promoted for a good story. That the ranking moved between retrains, purely from a MySQL-sourced refresh of the same generator's data, is itself a real finding: it's why the project has a champion/challenger retrain job and a registry history instead of a model frozen at first training.
* SMOTE does not help here. The positive rate is 18%, so the imbalance is mild, and SMOTE distorts probabilities, which is why every model is Platt-calibrated.
* **Decision rule:** approve while the predicted PD is below the loan's break-even PD. Break-even PD is margin / (margin + loss), so it depends on the loan's amount, rate and tenure. This beat a single global threshold on validation. Applications within ±30% of the threshold go to manual review.
* Hard policy rules (FOIR above 85%, age at maturity above 70) apply before the model.
* Gender and marital status are cleaned but **never used** as inputs, and the API doesn't accept them.

**Insurance (Health segment), test Aug-Oct 2026:**

| Model | RMSE (Rs) | MAE (Rs) | R² |
|---|---|---|---|
| Linear regression (raw target), best linear baseline | 11,026 | 5,900 | 0.696 |
| Linear regression (log target) | 11,640 | 5,284 | 0.662 |
| XGBoost (raw target) | 8,307 | 4,225 | 0.828 |
| XGBoost (log target) | 8,195 | 3,338 | 0.832 |
| **XGBoost (log target, tuned), champion** | **8,382** | **3,260** | **0.825** |

* RMSE is **24% lower than the linear baseline** (selected on validation RMSE: Rs 6,521 tuned vs Rs 6,588 for the untuned log-target model).
* **A validation-vs-test nuance, reported rather than hidden:** on the test/drift window, the untuned log-target XGBoost actually generalizes slightly better (RMSE Rs 8,195 vs the tuned champion's Rs 8,382) even though tuning won on validation. With only ~700 policies in the test window, that's a small, plausible validation-selection gap, not a bug - and a genuine "how do you know your tuning didn't overfit the validation set" interview answer.
* The gain over the linear baseline comes from the smoker × BMI interaction, which a linear model can't represent.
* The 80% error range covers 82% of test premiums: 84% for non-smokers but only 73% for smokers, where data is scarce and noisier. This is known and reported.

**Experiment tracking: MLflow.** Every candidate in both comparisons above is logged as its own MLflow run (params, metrics, fit time), with the two production champions registered in the MLflow Model Registry (`loan-champion`, `insurance-champion-point`) alongside `models/registry.json`. One deliberate choice worth explaining: this runs as a plain `sqlite:///...` tracking URI written directly by the training process, not a long-lived `mlflow server` container. MLflow 3.x's server starts several worker processes plus background job schedulers (trace archival, issue detection) meant for a shared team deployment - unnecessary weight, and a stability risk, for a single-user, zero-cost local project that has already hit Docker disk limits once (see the Quick start notes below). SQLite gives the same runs, params, metrics and Model Registry with nothing to keep alive; `mlflow ui` (not `mlflow server`) is the lightweight, on-demand viewer, run only when someone wants to look (`make mlflow-ui`).

**Monitoring.** Comparing the reference window with Aug-Oct 2026: interest-rate PSI is 0.15 and channel mix PSI is 0.12 (*watch*), and the default rate rose from 17.9% to 23.0%. The control period has PSI 0.005. The retrain job promotes a challenger only if it beats the champion on the latest labelled window; every decision is logged in `models/registry.json`.

## 4. Power BI dashboard

Four report pages on the standard 1280 x 720 Power BI canvas. They turn the models and monitoring from sections 2-3 into portfolio-level answers. Same champions, same registry, same data - nothing is re-estimated for the dashboard.

| | |
|---|---|
| **Why** | A model scores one application at a time. A credit head or pricing team asks portfolio questions: is the book getting riskier, where, is the model still working, and what does it earn? |
| **What** | Approval and default trends, decision quality at the live threshold, gains/lift, risk segmentation, premium growth and mix, model quality, drift and the champion/challenger registry. |
| **Which** | Cards, combo charts, bar/column charts, donuts, matrices, tables, a multi-row card, and a Between date slicer - all native Power BI visual types. |
| **Outcome** | The loan model separates risk and the approval rule makes money; risk is concentrated in a few predictable segments; drift from Aug 2026 is visible and traced to one input; the insurance model beats its linear baseline. See the outcomes list at the end of this section. |

### 4.1 Why a dashboard

| Question a stakeholder asks | Where it is answered |
|---|---|
| Is approval holding up, and is the book getting riskier? | Page 1 - Executive Overview |
| Is the approval rule worth money, and how good is the risk ranking? | Page 1 (decision quality) and Page 2 (gains and lift) |
| Which customers and segments drive defaults? | Page 2 - Risk Segmentation |
| Is premium growing, and what drives price? | Page 3 - Insurance Growth |
| Can we trust the models today, and what changed? | Page 4 - MLOps and Governance |

The README tables in section 3 are a snapshot. The dashboard puts model quality, drift and registry decisions beside the business numbers, so a reviewer can see whether the models are still doing their job.

### 4.2 What analysis is going on

| Analysis | How it is computed | Source |
|---|---|---|
| Approval vs default trend | Monthly default rate on matured loans next to the champion's approval rate for each month's applications | cleaned loan data, champion model |
| Decision quality at 0.30 | Approved/declined x repaid/defaulted counts on 21,838 matured loans | champion model, loan outcomes |
| Gains, lift, KS | Loans ranked by predicted PD into deciles; cumulative defaults captured and KS statistic | champion model |
| Risk segmentation | Default rate by CIBIL band, FOIR band and purpose x employment (cells need 100+ matured loans; top/bottom 10 need 150+) | cleaned loan data |
| Premium growth and mix | Monthly written premium, average premium, plan/zone/age/occupation splits; smoker loading = smoker average / non-smoker average premium per plan | cleaned insurance data (19,700 policies) |
| Model quality | Champion vs linear baseline, 12 candidate models, 80% interval coverage by predicted-premium decile | `reports/`, `models/registry.json` |
| Drift and governance | Monthly max PSI per portfolio against the reference window, PSI by feature, registry event log (25 events) | `src/lia/drift.py`, `models/registry.json` |

Data notes: the data is synthetic (see the data disclosure above). The window is Jan-Oct 2026. Default rate is shown only for matured loans, so Sep-Oct bars are empty until those loans mature. The insurance quality visuals show the metrics stored when the champion was trained; they are not re-scored for the dashboard.

### 4.3 Which visuals explain what

#### Page 1 - Executive Overview

![Executive Overview](docs/dashboard/01-executive-overview.png)

| Visual | Type | What it explains |
|---|---|---|
| Approval / YTD / AUC / default / YoY | Cards | Oct approval 76.0%, YTD 79.1%, champion test ROC-AUC 86.2%, Aug default rate 23.4%, Oct approval -3.5 pp vs Oct 2025 |
| Approval Rate vs Default Rate | Line and clustered column | Approval held near 80% until July, then fell to 73% in August as default rate rose to 23.4% |
| Book and Model Quality | Multi-row card | Rs 1,461 cr approved (74.8% of Rs 1,953 cr applied), +Rs 5.00 cr value vs -Rs 0.06 cr approving everything, KS 0.554 |
| Decision Quality (0.30) | Table, colour scale | Bad rate 8.3% on approvals; 58.5% of declined applications would have defaulted |
| Application Share by Channel, Approval by Segment | Donut, clustered bar | Branch 37%, Online 32%, DSA 22%, Partner 10%; Self-employed approval 73.7% vs Salaried 81.4% |
| CIBIL and FOIR Drift | Line (indexed, Jan = 100) | FOIR jumps from August while average CIBIL drifts down |

#### Page 2 - Risk Segmentation

![Risk Segmentation](docs/dashboard/02-risk-segmentation.png)

| Visual | Type | What it explains |
|---|---|---|
| Overall default, high-risk share, KS, top-decile capture | Cards | 18.0% default, 27.6% of the book above 60% FOIR, KS 0.554, riskiest decile captures 41.9% of defaults |
| Gains and Lift by PD Decile | Line and clustered column | Decile 1 defaults at 75.3% (4.18x lift); the model ranks risk, not just classifies |
| Risk Tier Composition | Donut | How the matured book splits across CIBIL bands |
| Default Rate by CIBIL / FOIR band | Column charts | CIBIL under 650 defaults 52.6% vs 5.5% above 800; FOIR above 80% defaults 43.6% vs 9.7% below 30% |
| Purpose x Employment | Matrix, colour scale | Self-employed business loans are worst (39.2%); self-employed home improvement is best (9.8%) |
| Top 10 highest / lowest-risk segments | Bar charts | Where to tighten policy and where to grow |

#### Page 3 - Insurance Growth

![Insurance Growth](docs/dashboard/03-insurance-growth.png)

| Visual | Type | What it explains |
|---|---|---|
| Premium written Oct / YTD, R², RMSE gain, coverage | Cards | Rs 3.52 cr in October, Rs 33.36 cr YTD (+18.3% like-for-like), R² 82.5%, RMSE 24% below baseline, 81.5% interval coverage |
| Premium Written by Month | Line and clustered column | Total premium against average premium per policy |
| Champion vs Linear Baseline | Table | RMSE Rs 8,382 vs Rs 11,026; R² 0.825 vs 0.696 |
| Share by Plan Type and Zone | Donuts | ULIP 42.5%, Nonpar 32.7%, Health 14.6%, Par 10.2% of Rs 103.8 cr; West is the largest zone |
| Avg Premium by Age Band and Occupation | Column, bar | Premium rises from Rs 26k (18-25) to Rs 77k (46-55); occupation barely moves price (Rs 50.0k-55.4k) |
| Smoker Loading by Plan Type | Table, colour scales | Health plans carry a 4.77x smoker loading; ULIP is 1.01x |

#### Page 4 - MLOps and Governance

![MLOps and Governance](docs/dashboard/04-mlops-governance.png)

| Visual | Type | What it explains |
|---|---|---|
| Registry events, loan PSI, insurance PSI, candidates | Cards | 25 registry events, loan max PSI 0.162 (watch), insurance 0.065 (stable), 12 candidate models |
| Drift Trend - Max PSI by Month | Line with 0.10 and 0.25 reference lines | Loan PSI stays under 0.03 until July, reaches 0.134 in August and peaks at 0.202 in September; insurance stays low |
| PSI by Feature | Bar, conditional colour | Interest rate (0.162) is the one input that moved; the rest are 0.035 or lower |
| Loan Candidates - Test AUC, Insurance Candidates - RMSE | Bar charts | All loan models sit within 0.02 AUC; the champion is highlighted |
| Model Registry Event Log | Table, event colours | Every trained / promoted / challenger rejected / retrain skipped decision, newest first |
| Interval Coverage by Decile | Column with 80% target | Coverage is 69-94% by decile; off-target deciles are flagged red |

### 4.4 Outcomes

1. **The risk ranking works and the approval rule makes money.** The riskiest decile defaults at 75.3% and holds 41.9% of all defaults (KS 0.554). The approved book has an 8.3% bad rate against 18.0% overall, while 58.5% of declined applications would have defaulted. Over the test window the rule earns about Rs 5.00 cr, where approving everything loses Rs 0.06 cr.
2. **Risk is concentrated and easy to act on.** CIBIL under 650, FOIR above 80% and self-employed business loans are the clear hot spots. 27.6% of the book sits above 60% FOIR.
3. **Drift is real, visible, and traced to one input.** From August the default rate jumps to 23.4% and approval falls to 73%. PSI crosses the 0.10 watch line and the interest-rate input accounts for it. This is why the project has monitoring and a champion/challenger retrain job.
4. **The insurance model earns its complexity.** RMSE is 24% below the linear baseline (R² 0.825 vs 0.696). Price is driven by age and smoker status, not occupation, and the smoker loading sits in protection plans (Health 4.77x), not investment-linked ones.
5. **Known limits are shown, not hidden.** Interval coverage misses the 80% target in some deciles (69% in decile 7), and PSI sat in the watch band, not alert. Both are reported in the model cards and under the limitations below.

> **About these images.** They are rendered from the project's own outputs (`reports/`, `models/registry.json` and the cleaned data) to the Power BI report layout and visual types described above. They are design renders, not screenshots captured from Power BI Desktop.

## 5. Repository map

| Path | What |
|---|---|
| `src/lia/cleaning/` | deterministic row-level cleaning. Imputation lives in the pipelines, so it is fitted on train only |
| `src/lia/features.py` | FOIR, LTV, loan-to-income, assets; protected attributes excluded |
| `src/lia/loan_train.py`, `insurance_train.py` | comparison, tuning, calibration, intervals, plots |
| `src/lia/tracking.py` | fail-soft MLflow wrapper: every candidate logged, champions registered |
| `src/lia/metrics.py` | ROC-AUC, MCC, the money-based approval rule |
| `src/lia/drift.py`, `retrain.py`, `scheduler.py` | PSI/KS monitoring, champion/challenger, scheduler |
| `src/lia/api.py` | FastAPI service: decision, reason codes, what-if amount, queue, quotes, monitoring - and serves `web/` |
| `web/` | Dashboard: static HTML/CSS/JS, no build step - `index.html` (shell), `css/app.css` (Dark/Light/Sunset themes), `js/` (API client, charts, 6 pages) |
| `sql/` | DDL (generated by `scripts/gen_ddl.py`) and analytics views |
| `reports/` | comparison tables, figures, drift reports, data-quality report |
| `tests/` | 22 tests: cleaning, metrics, drift, SQL views (on SQLite), API contract |

## 6. Quick start (free, local)

```bash
cp .env.example .env            # set your own passwords
docker compose up --build       # mysql -> bootstrap (load, clean, train, drift) -> api + scheduler
# dashboard + API: http://localhost:8001   (interactive API docs at http://localhost:8001/docs)
```

Host ports (3306 MySQL, 8001 API/dashboard, 5000 MLflow UI) are overridable - if one is already taken by
another project on your machine, set `MYSQL_PORT` / `API_PORT` / `MLFLOW_UI_PORT` in `.env` instead of
editing `docker-compose.yml`.

Without Docker:

```bash
pip install -r requirements-dev.txt
export PYTHONPATH=src
python -m lia.etl                 # raw -> data/processed/*.parquet
python -m lia.loan_train          # ~1-2 min on a laptop
python -m lia.insurance_train
python -m lia.drift --kind loan --current new
uvicorn lia.api:app --port 8000   # dashboard + API: http://localhost:8000
pytest -q
```

Every training run (loan and insurance) is logged to MLflow automatically - no setup needed, no extra container running by default. To browse it:

```bash
docker compose --profile tools run --rm --service-ports mlflow-ui     # or: make mlflow-ui
# http://localhost:5000
```

## 7. Limitations (stated up front)

1. Synthetic data. The default outcome comes from a documented generator, so AUC measures the pipeline, not real credit risk.
2. The money rule uses assumptions in `config.py` (cost of funds 7.5%, EAD 65%, recoveries estimated from history).
3. SMOTE is applied after one-hot encoding. SMOTENC would be the purist choice for mixed data.
4. The SQL views are tested on SQLite with shims for `STR_TO_DATE`/`DATEDIFF`, and on MySQL through `docker compose`.
5. MLflow uses a local SQLite backend by design, not a shared tracking server (see **Experiment tracking: MLflow** above) - fine for one person's laptop, not for a team sharing experiment history.

See [`docs/GCP_MAPPING.md`](docs/GCP_MAPPING.md) for how this maps to GCP.
