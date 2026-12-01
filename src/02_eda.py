"""
Step 2: Exploratory data analysis (2 charts).
Run from the project root, after step 1:  python src/02_eda.py
Writes charts/01_default_by_grade.png and charts/02_default_by_loan_to_income.png
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

OUT, CH = Path("outputs"), Path("charts")
CH.mkdir(exist_ok=True)
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left",
})
RED, GREY, DARK = "#B03A2E", "#B8BEC4", "#3B4248"

df = pd.read_csv(OUT / "credit_risk_clean.csv")
T = "loan_status"
overall = df[T].mean()
print(f"Loans: {len(df):,} | default rate: {overall:.1%}\n")

# ---------------------------------------------------------------- summary tables
num = ["person_age", "person_income", "person_emp_length", "loan_amnt", "loan_int_rate",
       "loan_percent_income", "cb_person_cred_hist_length"]
print("Median by outcome (0 = repaid, 1 = default):")
print(df.groupby(T)[num].median().round(2).T.to_string(), "\n")

for c in ["loan_grade", "person_home_ownership", "loan_intent", "cb_person_default_on_file"]:
    t = df.groupby(c)[T].agg(rate="mean", loans="size").sort_values("rate", ascending=False)
    print(f"Default rate by {c}:\n{t.round(3).to_string()}\n")

bands = {
    "loan_percent_income": [-0.01, 0.1, 0.2, 0.3, 0.4, 1.0],
    "person_income": [0, 25_000, 40_000, 60_000, 80_000, 120_000, 3e6],
    "loan_int_rate": [0, 7, 9, 11, 13, 15, 30],
    "person_emp_length": [-1, 1, 3, 6, 10, 70],
}
for c, b in bands.items():
    t = df.groupby(pd.cut(df[c], b), observed=True)[T].agg(rate="mean", loans="size")
    print(f"Default rate by {c} band:\n{t.round(3).to_string()}\n")

# ---------------------------------------------------------------- association tests
rows = []
for c in ["person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file"]:
    ct = pd.crosstab(df[c], df[T])
    chi2, p, _, _ = stats.chi2_contingency(ct)
    rows.append((c, "Cramer's V", np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))), p))
for c in num:
    a, b = df.loc[df[T] == 1, c].dropna(), df.loc[df[T] == 0, c].dropna()
    u, p = stats.mannwhitneyu(a, b)
    rows.append((c, "P(default > repaid)", u / (len(a) * len(b)), p))
tests = pd.DataFrame(rows, columns=["variable", "effect_measure", "effect_size", "p_value"])
print("Association with default (large n makes tiny effects significant; judge by effect size):")
print(tests.round(4).to_string(index=False), "\n")

# ---------------------------------------------------------------- data warning: near-deterministic segment
seg = df["person_home_ownership"].isin(["RENT", "OTHER"]) & (df["loan_percent_income"] > 0.30)
print(f"SEGMENT CHECK: renters/other with loan above 30% of income: n={seg.sum():,} ({seg.mean():.1%} of loans), "
      f"default rate {df.loc[seg, T].mean():.1%}, share of all defaults {df.loc[seg, T].sum() / df[T].sum():.1%}")
print(f"Default rate for everyone else: {df.loc[~seg, T].mean():.1%}\n")

# ---------------------------------------------------------------- chart 1: default rate by grade
g = df.groupby("loan_grade")[T].mean()
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(g.index, g.values * 100, color=GREY, width=0.65)
ax.bar(g.index[g.values > 0.5], g.values[g.values > 0.5] * 100, color=RED, width=0.65)
for i, v in enumerate(g.values):
    ax.text(i, v * 100 + 1.5, f"{v:.0%}", ha="center", fontsize=9, color=DARK)
ax.axhline(overall * 100, color=DARK, ls="--", lw=0.8)
ax.text(len(g) - 0.5, overall * 100 + 1.5, f"Average {overall:.0%}", ha="right", fontsize=8, color=DARK)
ax.set_ylim(0, 110)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("Loan grade (A = best)")
ax.set_title("Default rate rises steeply from grade D")
fig.tight_layout()
fig.savefig(CH / "01_default_by_grade.png")
plt.close(fig)

# ---------------------------------------------------------------- chart 2: loan-to-income by home ownership
labels = ["Under 10%", "10-20%", "20-30%", "Over 30%"]
df["lti"] = pd.cut(df["loan_percent_income"], [-0.01, 0.1, 0.2, 0.3, 5], labels=labels)
df["group"] = np.where(df["person_home_ownership"].isin(["RENT", "OTHER"]), "Renters / other", "Owners / mortgage")
t = df.groupby(["lti", "group"], observed=True)[T].mean().unstack()
print("Default rate by loan-to-income band and home ownership group:")
print(t.round(3).to_string(), "\n")
fig, ax = plt.subplots(figsize=(7.5, 4))
x = np.arange(len(labels))
w = 0.36
for k, (grp, col) in enumerate([("Owners / mortgage", GREY), ("Renters / other", RED)]):
    vals = t[grp].values * 100
    ax.bar(x + (k - 0.5) * w, vals, w, color=col, label=grp)
    for xi, v in zip(x + (k - 0.5) * w, vals):
        ax.text(xi, v + 1.5, f"{v:.0f}%", ha="center", fontsize=9, color=DARK)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 112)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_xlabel("Loan as a share of annual income")
ax.set_title("Every renter with a loan above 30% of income defaulted")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(CH / "02_default_by_loan_to_income.png")
plt.close(fig)
print("Saved 2 charts to charts/")
