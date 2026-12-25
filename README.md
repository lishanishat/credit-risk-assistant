# Credit Risk Assistant

**Follow-up project:** [credit-model-replay](https://github.com/lishanishat/credit-model-replay) backtests this kind of model on later loans: out-of-time validation, calibration, cutoffs and delayed outcomes.

A Streamlit app that takes a loan applicant's details and returns a LightGBM estimate of the probability of default, with notebooks for data cleaning and model comparison on LendingClub loans.

> Built together by a three-person AI4ALL team: Joseph Salvador, Fenet Diriba and Lisha Nishat ([original repo](https://github.com/a-jaa/flit)).

## What it does

- Takes 25 inputs (income, loan amount, grade, interest rate, credit history and more)
- Returns a probability of default
- Flags the applicant as high risk when that probability is 0.45 or higher

The app does not explain its predictions.

The saved model (`credit_risk_model.lgb`) is a small demo model trained on 1,115 loans, so treat the app as a demo.

## The data

- **Source:** [LendingClub accepted loans, 2007–2018Q4](https://www.kaggle.com/datasets/wordsforthewise/lending-club) (Kaggle), 2,260,701 rows
- The full file has 1,348,099 loans with a resolved outcome (fully paid, charged off or default), about 20% of them defaults
- The results below use a sample of 89,857 resolved loans: every 10th resolved loan from a partial copy of the file, none issued before 2014

## Method

**Leakage removal.** The cleaning notebook drops 37 columns that are only known after a loan is issued, such as payments received, recoveries, later credit scores, and hardship and settlement records.

**Features.** The models use 25 columns available when a loan is issued, including LendingClub's own `grade`, `sub_grade`, `int_rate` and `installment`.

**Class imbalance.** About 20% of loans default, so plain accuracy is misleading. All three models use class weighting.

**Threshold.** The evaluation notebook sweeps LightGBM cutoffs from 0.25 to 0.60 for the best default-class F1. The app's 0.45 is hard-coded.

## Results

Measured in December 2026 by retraining the three models with the notebook's settings on the 89,857-loan sample, with a stratified 70/30 split. These are fresh numbers, so they differ slightly from the table in `model_evaluation.ipynb`. The script that produced these results is not included in this repository.

| Model | AUC-ROC | Precision (default) | Recall (default) | F1 | Threshold |
|---|---|---|---|---|---|
| Logistic Regression (SGD) | 0.715 | 0.327 | 0.673 | 0.440 | 0.50 |
| Random Forest | 0.715 | 0.327 | 0.656 | 0.437 | 0.50 |
| LightGBM | 0.711 | 0.350 | 0.576 | 0.436 | 0.50 |
| LightGBM | 0.711 | 0.326 | 0.653 | 0.435 | 0.45 |

The saved model used by the app, scored on the same test split at 0.45: AUC 0.667, precision 0.341, recall 0.292, F1 0.315.

## Limitations

- The data contains only accepted loans, so any bias in the original approval decisions carries into the model
- The split is random, not by date, so these figures do not show how the model would do on later loans
- Missing values are filled with medians of the whole dataset before splitting

## Run the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app runs from the saved model file and does not need the dataset.

The notebooks were written in Google Colab. To rerun them, download the dataset from Kaggle and run `notebooks/data_cleaning.ipynb`, then `notebooks/model_evaluation.ipynb`. The last cell of the second one uses `google.colab` to download the model.

## Repo structure

```
notebooks/
  data_cleaning.ipynb      # raw loans to a cleaned table
  model_evaluation.ipynb   # train/test split, 3 models, threshold sweep
app.py                     # Streamlit app: inputs to probability of default
credit_risk_model.lgb      # saved LightGBM model used by the app
requirements.txt
```

## Not done yet

- [ ] Retrain on the full dataset and replace the saved model
- [ ] Out-of-time validation: train on earlier loans, test on later ones
- [ ] SHAP analysis and per-loan explanations
- [ ] Evaluate against the rejected-loans file

## References

- Ke et al., *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*, NeurIPS 2017
- LendingClub dataset via Kaggle: `wordsforthewise/lending-club`
