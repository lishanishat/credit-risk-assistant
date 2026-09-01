# Credit Risk Assistant

A machine learning application that predicts a loan applicant's probability of default and explains each decision in plain language, using SHAP. Built on 2.26M real LendingClub loans (2007–2018).

> Originally built as a three-person class project with Joseph Salvador and Fenet Diriba ([original repo](https://github.com/a-jaa/credit-risk-assistant)). This fork extends the project with full-dataset training, time-based validation, SHAP analysis, and documentation — see [Roadmap](#roadmap).

<!-- [Screenshot of the Streamlit app goes here] -->

## What it does

- Takes applicant details (income, loan amount, credit history, and more)
- Returns a **probability of default** and an accept/reject signal
- Explains **which factors drove the decision** — so a rejection comes with a reason, not a black-box "no"

## The data

- **Source:** [LendingClub accepted loans, 2007–2018Q4](https://www.kaggle.com/datasets/wordsforthewise/lending-club) (Kaggle) — 2,260,701 loans
- After keeping only loans with a **resolved outcome** (fully paid or charged off), ~1.35M loans remain, with a ~20% default rate
- The model uses **only information known at application time** (see below)

## Key methodological decisions

**Leakage removal.** The raw data contains ~37 columns that only exist *after* a loan's outcome is known — total payments received, recoveries, late-loan credit scores, hardship and settlement records. Any model trained on these "predicts" the outcome using the outcome itself. All were removed so the model sees only what a lender knows at origination.

**Survivorship bias (acknowledged, not solved).** The dataset contains only *accepted* loans — rejected applicants were never in it. Whatever bias shaped those original approval decisions is inherited by any model trained on this data. This is a known open problem in credit modeling (reject inference); evaluating against the rejected-loans file is on the roadmap.

**Class imbalance.** With ~20% defaults, plain accuracy is misleading (predicting "nobody defaults" scores 80%). All models use class weighting, and the final model's decision threshold was tuned by sweeping cutoffs from 0.25–0.60 and selecting the best default-class F1.

## Models & results

Current results — trained on a 10% sample (~135K loans, 25 application-time features), stratified 70/30 split:

| Model | AUC-ROC | Precision (default) | Recall (default) | F1 | Threshold |
|---|---|---|---|---|---|
| Logistic Regression (SGD) | 0.715 | 0.33 | 0.67 | 0.44 | 0.50 |
| Random Forest | 0.717 | 0.35 | 0.60 | 0.44 | 0.50 |
| **LightGBM** (used in app) | 0.711 | 0.34 | 0.64 | **0.45** | 0.45 |

Precision around 0.34 means roughly two of three flagged loans are false alarms — an expected trade-off at this base rate when recall is prioritized, since missing a true default costs a lender far more than a false flag.

**Why LightGBM?** The three models score within noise of each other on AUC. LightGBM was chosen because it integrates directly with SHAP — and since the entire point of this project is *explaining* decisions, explainability outweighed a marginal metric difference.

## Run the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app runs from the saved model file (`credit_risk_model.lgb`) and does not require the dataset at runtime.

To retrain: download the dataset from Kaggle, then run the notebooks in order (`notebooks/data_cleaning.ipynb` → `notebooks/model_evaluation.ipynb`).

## Repo structure

notebooks/
  data_cleaning.ipynb      # 2.26M rows → cleaned, leakage-free, model-ready table
  model_evaluation.ipynb   # train/test split, 3 models, threshold tuning, results
app.py                     # Streamlit app: inputs → probability + SHAP explanation
credit_risk_model.lgb      # saved LightGBM model used by the app
requirements.txt

## Roadmap

Work in progress on this fork:

- [ ] **Retrain on the full ~1.35M-row dataset** (current results use a 10% sample)
- [ ] **Out-of-time validation** — train on loans issued through 2016, test on 2017–2018, matching how lenders actually validate credit models
- [ ] **SHAP analysis in the notebooks** — global feature importance + individual-loan explanations (currently only in the app)
- [ ] Compute the results table from live variables instead of hardcoded values
- [ ] Evaluate against the rejected-loans file to measure survivorship bias directly

## References

- Lundberg & Lee, *A Unified Approach to Interpreting Model Predictions* (SHAP), NeurIPS 2017
- Ke et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS 2017
- LendingClub dataset via Kaggle: `wordsforthewise/lending-club`
