# Credit Risk Analysis: Loan Default Prediction

Python project that cleans a loan dataset, explores what drives default, and compares three models for predicting it. Full findings are in **[REPORT.md](REPORT.md)**.

## Steps

| Step | Script | What it does |
|---|---|---|
| 1 | `src/01_clean.py` | Removes duplicates and impossible values, flags missing data |
| 2 | `src/02_eda.py` | Explores default rates by borrower and loan characteristics (charts 1-2) |
| 3 | `src/03_model.py` | Trains logistic regression, random forest and gradient boosting; evaluates them; ranks the drivers of default and shows the effect of a stricter approval policy (charts 3-6) |

## Results (held-out test set, 6,483 loans)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Baseline (always "repaid") | 0.781 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic regression | 0.859 | 0.671 | 0.694 | 0.682 | 0.873 |
| Random forest | 0.934 | 0.960 | 0.729 | 0.829 | 0.930 |
| **Gradient boosting** | 0.933 | 0.956 | 0.727 | 0.826 | **0.939** |

Preprocessing sits inside pipelines, and the model, hyperparameters and decision threshold were all chosen on training data only.

**Data caveat:** the dataset's Kaggle page describes its columns as simulating credit bureau data, so these are not real loan records. Consistent with that, every renter or "other" borrower whose loan exceeds 30% of income defaulted (2,355 of 2,355 loans, a third of all defaults), a pattern real data rarely shows, so full-sample scores are flattered. Excluding that group, the best model's ROC-AUC is **0.91** with about 59% recall at 92% precision.

## Key findings
- Default rises sharply once a loan exceeds 30% of income, and falls as income rises.
- Loan grades D to G default far more often than A to C.
- Strongest predictors: loan-to-income, income, home ownership, loan purpose, loan grade and interest rate.
- Application data alone (no grade, no interest rate) still reaches ROC-AUC 0.89.
- Approving only the safest 80% of applicants cuts the default rate among approved loans from 21.9% to 6.2%.

![Default rate by grade](charts/01_default_by_grade.png)
![Loan-to-income and home ownership](charts/02_default_by_loan_to_income.png)
![Model comparison](charts/03_model_comparison.png)
![ROC curves](charts/04_roc_curves.png)
![Feature importance](charts/05_feature_importance.png)
![Approval curve](charts/06_approval_curve.png)

## Run it
The dataset is not stored in this repository. Download `credit_risk_dataset.csv` from **[Kaggle: Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset)** and save it as `data/credit_risk_dataset.csv`.

Dataset licence: [CC0 1.0 Universal (public domain dedication)](https://creativecommons.org/publicdomain/zero/1.0/).

```bash
pip install -r requirements.txt
python src/01_clean.py
python src/02_eda.py
python src/03_model.py     # about 5 minutes on one CPU core
```
Scripts write intermediate files to `outputs/` and charts to `charts/`.

## Limitations
The data is described as simulated, so the findings illustrate the method rather than real-world lending behaviour. No dates (no test on later loans), no loss amounts (no profit analysis), no country or currency stated, and a rule-like segment in the outcome (above). Age and home ownership are model inputs, which would need a fair-lending review before any real use.

## Tech
Python, pandas, NumPy, scikit-learn, SciPy, matplotlib.

