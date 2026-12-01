"""
Step 1: Data cleaning.
Run from the project root:  python src/01_clean.py
Reads  data/credit_risk_dataset.csv
Writes outputs/credit_risk_clean.csv and outputs/cleaning_log.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/credit_risk_dataset.csv")
OUT = Path("outputs")
OUT.mkdir(exist_ok=True)

if not RAW.exists():
    sys.exit(f"Dataset not found at {RAW}. Download it and place it in the data/ folder (see README).")

log = []


def say(msg):
    print(msg)
    log.append(msg)


df = pd.read_csv(RAW)
say(f"Raw shape: {df.shape}")

# 1. Data types: standardise categorical text
for c in ["person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file"]:
    df[c] = df[c].astype("string").str.strip().str.upper()
assert set(df["loan_status"].unique()) <= {0, 1}
say("Types: categorical text standardised; loan_status is binary (1 = default)")

# 2. Duplicates
n_dup = int(df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
say(f"Duplicates: removed {n_dup} exact duplicate rows -> {len(df)} rows")

# 3. Missing values (reported before any treatment)
miss = df.isna().sum()
for c, n in miss[miss > 0].items():
    say(f"Missing: {c} = {n} ({n / len(df):.1%})")
say(f"Default rate when employment length is missing: {df.loc[df['person_emp_length'].isna(), 'loan_status'].mean():.1%} "
    f"(overall {df['loan_status'].mean():.1%}) -> missingness is informative")
say(f"Default rate when interest rate is missing: {df.loc[df['loan_int_rate'].isna(), 'loan_status'].mean():.1%}")

# 4. Impossible or implausible values
bad_age = df["person_age"] > 100
say(f"Invalid: {int(bad_age.sum())} rows with age above 100 (max {df['person_age'].max()}) -> dropped")
df = df.loc[~bad_age].reset_index(drop=True)

bad_emp = df["person_emp_length"] > (df["person_age"] - 14)
say(f"Invalid: {int(bad_emp.sum())} rows with employment length above age minus 14 (e.g. 123 years) -> set to missing")
df.loc[bad_emp, "person_emp_length"] = np.nan

bad_hist = df["cb_person_cred_hist_length"] > (df["person_age"] - 16)
say(f"Invalid: {int(bad_hist.sum())} rows with credit history longer than age minus 16 -> set to missing")
df.loc[bad_hist, "cb_person_cred_hist_length"] = np.nan

say(f"Outliers: {int((df['person_income'] > 500_000).sum())} rows with income above 500,000 "
    f"(max {df['person_income'].max():,}) -> kept; log transform used in modelling")
n_ratio = int(((df["loan_amnt"] / df["person_income"]).round(2) - df["loan_percent_income"]).abs().gt(0.011).sum())
say(f"Consistency: loan_percent_income differs from loan_amnt / income in {n_ratio} rows "
    f"(maximum loan is exactly {df['loan_amnt'].max():,}, so large loans may be truncated) -> kept as given")

# 5. Missing-value flags (imputation happens inside the model pipeline, so no test-set leakage)
df["emp_length_missing"] = df["person_emp_length"].isna().astype(int)
df["int_rate_missing"] = df["loan_int_rate"].isna().astype(int)
say("Added flags emp_length_missing and int_rate_missing; NaNs kept and imputed inside cross-validation")

# 6. Final checks
assert not df.duplicated().any()
say(f"Clean shape: {df.shape} | default rate: {df['loan_status'].mean():.2%}")

df.to_csv(OUT / "credit_risk_clean.csv", index=False)
(OUT / "cleaning_log.txt").write_text("\n".join(log))
