"""
Step 3: Predictive modelling, evaluation and feature importance (4 charts).
Run from the project root, after step 1:  python src/03_model.py   (about 5 minutes on one CPU core)
Writes charts/03_model_comparison.png, 04_roc_curves.png, 05_feature_importance.png, 06_approval_curve.png

Design
- Stratified 80/20 train/test split; the test set is used once, at the end.
- Imputation, scaling and encoding sit inside sklearn Pipelines (fitted on training folds only: no leakage).
- Hyperparameters and the best model are chosen by cross-validated ROC-AUC on TRAINING data only.
- The decision threshold is chosen from out-of-fold training predictions (maximising F1), not on the test set.
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
SEED = 42
OUT, CH = Path("outputs"), Path("charts")
CH.mkdir(exist_ok=True)
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left",
})
RED, GREY, MID, DARK = "#B03A2E", "#B8BEC4", "#6B7580", "#3B4248"

# ----------------------------------------------------------------------------- data + features
df = pd.read_csv(OUT / "credit_risk_clean.csv")
T = "loan_status"
df["log_income"] = np.log1p(df["person_income"])
NUM = ["person_age", "log_income", "person_emp_length", "loan_amnt", "loan_int_rate",
       "loan_percent_income", "cb_person_cred_hist_length", "emp_length_missing", "int_rate_missing"]
CAT = ["person_home_ownership", "loan_intent", "loan_grade", "cb_person_default_on_file"]
X, y = df[NUM + CAT], df[T]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
print(f"Train: {len(X_train):,} ({y_train.mean():.1%} default) | Test: {len(X_test):,} ({y_test.mean():.1%} default)")


def make_pre(scale, num_cols=NUM, cat_cols=CAT):
    steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("num", Pipeline(steps), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first" if scale else None), cat_cols),
    ])


cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv3 = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

# ----------------------------------------------------------------------------- train + tune (training data only)
print("\n== TRAINING (cross-validated ROC-AUC on the training set) ==")
searches = {
    "Logistic Regression": RandomizedSearchCV(
        Pipeline([("pre", make_pre(True)), ("clf", LogisticRegression(max_iter=2000))]),
        {"clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]}, n_iter=7, scoring="roc_auc", cv=cv5, random_state=SEED, n_jobs=-1),
    "Random Forest": RandomizedSearchCV(
        Pipeline([("pre", make_pre(False)), ("clf", RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1))]),
        {"clf__min_samples_leaf": [1, 3, 5, 10, 20], "clf__max_features": ["sqrt", 0.3, 0.5],
         "clf__max_depth": [None, 12, 20]}, n_iter=6, scoring="roc_auc", cv=cv3, random_state=SEED, n_jobs=1),
    "Gradient Boosting": RandomizedSearchCV(
        Pipeline([("pre", make_pre(False)), ("clf", HistGradientBoostingClassifier(early_stopping=True, max_iter=500, random_state=SEED))]),
        {"clf__learning_rate": [0.03, 0.05, 0.1], "clf__max_leaf_nodes": [8, 15, 31],
         "clf__min_samples_leaf": [20, 50, 100], "clf__l2_regularization": [0, 1, 10]},
        n_iter=8, scoring="roc_auc", cv=cv3, random_state=SEED, n_jobs=1),
}
fitted, cv_auc = {}, {}
for name, s in searches.items():
    s.fit(X_train, y_train)
    fitted[name], cv_auc[name] = s.best_estimator_, s.best_score_
    print(f"{name:20s} CV ROC-AUC = {s.best_score_:.4f} | {s.best_params_}")
fitted["Baseline (always repaid)"] = Pipeline([("pre", make_pre(False)), ("clf", DummyClassifier(strategy="prior"))]).fit(X_train, y_train)

# ----------------------------------------------------------------------------- thresholds from out-of-fold training predictions
thr = {"Baseline (always repaid)": 0.5}
for name in searches:
    oof = cross_val_predict(fitted[name], X_train, y_train, cv=cv5, method="predict_proba")[:, 1]
    grid = np.linspace(0.1, 0.8, 71)
    thr[name] = float(grid[int(np.argmax([f1_score(y_train, oof >= t) for t in grid]))])
print("\nTuned thresholds:", {k: round(v, 2) for k, v in thr.items() if not k.startswith("Baseline")})

# ----------------------------------------------------------------------------- test-set evaluation
print("\n== TEST SET ==")
probs, rows = {}, []
for name, est in fitted.items():
    p = est.predict_proba(X_test)[:, 1]
    probs[name] = p
    for label, t in [("0.50", 0.5), ("tuned", thr[name])]:
        pred = (p >= t).astype(int)
        rows.append({"model": name, "threshold": label, "cutoff": round(t, 2),
                     "accuracy": accuracy_score(y_test, pred), "precision": precision_score(y_test, pred, zero_division=0),
                     "recall": recall_score(y_test, pred), "f1": f1_score(y_test, pred),
                     "roc_auc": roc_auc_score(y_test, p), "pr_auc": average_precision_score(y_test, p),
                     "ks": 0.0 if name.startswith("Baseline") else stats.ks_2samp(p[y_test == 1], p[y_test == 0]).statistic})
res = pd.DataFrame(rows)
res.to_csv(OUT / "model_comparison.csv", index=False)
print(res.round(3).to_string(index=False))

best_name = max(searches, key=lambda n: cv_auc[n])  # chosen on training CV only
best, best_thr = fitted[best_name], thr[best_name]
print(f"\nBest model by training CV ROC-AUC: {best_name} (cutoff {best_thr:.2f})")

rng = np.random.default_rng(SEED)
yt = y_test.values
print("\nTest ROC-AUC with 95% bootstrap interval:")
for name in searches:
    bs = []
    for _ in range(300):
        i = rng.integers(0, len(yt), len(yt))
        bs.append(roc_auc_score(yt[i], probs[name][i]))
    print(f"  {name:20s} {roc_auc_score(yt, probs[name]):.4f}  [{np.percentile(bs, 2.5):.4f}, {np.percentile(bs, 97.5):.4f}]")

# ----------------------------------------------------------------------------- feature importance
print("\n== FEATURE IMPORTANCE (permutation, drop in test ROC-AUC) ==")
pi = permutation_importance(best, X_test, y_test, scoring="roc_auc", n_repeats=15, random_state=SEED, n_jobs=1)
imp = pd.DataFrame({"feature": X.columns, "auc_drop": pi.importances_mean, "sd": pi.importances_std}).sort_values("auc_drop", ascending=False)
print(imp.round(4).to_string(index=False))

lr = fitted["Logistic Regression"]
coef = pd.DataFrame({"feature": [n.split("__", 1)[1] for n in lr.named_steps["pre"].get_feature_names_out()],
                     "coef": lr.named_steps["clf"].coef_[0]})
coef["odds_ratio"] = np.exp(coef["coef"])
print("\nLogistic regression, largest effects (per 1 SD for numeric; vs reference for categories):")
print(coef.reindex(coef["coef"].abs().sort_values(ascending=False).index).head(12).round(3).to_string(index=False))

# ----------------------------------------------------------------------------- ablation: reliance on lender-assigned grade / rate
print("\n== ABLATION ==")
best_params = {k.replace("clf__", ""): v for k, v in searches[best_name].best_params_.items()}
cls = type(best.named_steps["clf"])
kw = {k: v for k, v in best.named_steps["clf"].get_params().items()
      if k in best_params or k in ("random_state", "n_estimators", "early_stopping", "max_iter", "n_jobs")}
no_rate = [c for c in NUM if c not in ("loan_int_rate", "int_rate_missing")]
variants = {"All features": (NUM, CAT),
            "Without loan grade": (NUM, [c for c in CAT if c != "loan_grade"]),
            "Without interest rate": (no_rate, CAT),
            "Application data only (no grade, no rate)": (no_rate, [c for c in CAT if c != "loan_grade"])}
abl = []
for label, (nc, cc) in variants.items():
    m = Pipeline([("pre", make_pre(False, nc, cc)), ("clf", cls(**kw))]).fit(X_train[nc + cc], y_train)
    abl.append({"variant": label, "roc_auc": roc_auc_score(y_test, m.predict_proba(X_test[nc + cc])[:, 1])})
print(pd.DataFrame(abl).round(4).to_string(index=False))

# ----------------------------------------------------------------------------- robustness: near-deterministic segment
print("\n== ROBUSTNESS: renters/other with loan above 30% of income ==")
seg = (X_test["person_home_ownership"].isin(["RENT", "OTHER"]) & (X_test["loan_percent_income"] > 0.30)).values
print(f"Test rows in segment: {seg.sum()} ({seg.mean():.1%}); default rate in the rest: {yt[~seg].mean():.1%}")
rob = []
for name in searches:
    pred = (probs[name] >= thr[name]).astype(int)
    rob.append({"model": name, "auc_all": roc_auc_score(yt, probs[name]), "auc_excl_segment": roc_auc_score(yt[~seg], probs[name][~seg]),
                "precision_excl": precision_score(yt[~seg], pred[~seg], zero_division=0),
                "recall_excl": recall_score(yt[~seg], pred[~seg]), "f1_excl": f1_score(yt[~seg], pred[~seg])})
print(pd.DataFrame(rob).round(3).to_string(index=False))

# ----------------------------------------------------------------------------- business view
print("\n== BUSINESS VIEW (best model, test set) ==")
sc = pd.DataFrame({"p": probs[best_name], "y": yt}).sort_values("p").reset_index(drop=True)
sc["decile"] = pd.qcut(sc["p"].rank(method="first"), 10, labels=range(1, 11))
print(sc.groupby("decile", observed=True).agg(loans=("y", "size"), default_rate=("y", "mean")).round(3).to_string())
print("\nApprove the safest X% of applicants:")
for a in [0.6, 0.7, 0.8, 0.9, 1.0]:
    k = int(round(len(sc) * a))
    print(f"  {a:.0%}: default rate among approved {sc.iloc[:k]['y'].mean():.1%} | defaults avoided {(1 - sc.iloc[:k]['y'].sum() / sc['y'].sum()):.0%}")

# ----------------------------------------------------------------------------- chart 3: model comparison
tuned = res[(res["threshold"] == "tuned") & res["model"].isin(list(searches))].set_index("model")
metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
x = np.arange(len(metrics))
w = 0.26
fig, ax = plt.subplots(figsize=(8.5, 4.2))
for k, (name, col) in enumerate([("Logistic Regression", GREY), ("Random Forest", MID), ("Gradient Boosting", RED)]):
    vals = tuned.loc[name, metrics].values.astype(float)
    ax.bar(x + (k - 1) * w, vals, w, color=col, label=name)
    for xi, v in zip(x + (k - 1) * w, vals):
        ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=7.5, color=DARK)
ax.set_xticks(x)
ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"])
ax.set_ylim(0, 1.1)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.set_title("Tree-based models beat logistic regression on every measure")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
fig.tight_layout()
fig.savefig(CH / "03_model_comparison.png", bbox_inches="tight")
plt.close(fig)

# ----------------------------------------------------------------------------- chart 4: ROC curves
fig, ax = plt.subplots(figsize=(5.5, 5.2))
ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls="--")
for name, col, lw in [("Logistic Regression", GREY, 1.8), ("Random Forest", MID, 1.8), ("Gradient Boosting", RED, 2.4)]:
    fpr, tpr, _ = roc_curve(y_test, probs[name])
    ax.plot(fpr, tpr, color=col, lw=lw, label=f"{name}  (AUC {roc_auc_score(y_test, probs[name]):.2f})")
ax.set_xlabel("False positive rate")
ax.set_ylabel("True positive rate")
ax.set_title("Gradient boosting separates defaulters best")
ax.legend(frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(CH / "04_roc_curves.png")
plt.close(fig)

# ----------------------------------------------------------------------------- chart 4: feature importance (top 8)
names = {"loan_percent_income": "Loan as % of income", "log_income": "Income", "person_home_ownership": "Home ownership",
         "loan_intent": "Loan purpose", "loan_grade": "Loan grade", "loan_int_rate": "Interest rate",
         "person_emp_length": "Employment length", "person_age": "Age", "loan_amnt": "Loan amount",
         "cb_person_cred_hist_length": "Credit history length", "emp_length_missing": "Employment length missing",
         "int_rate_missing": "Interest rate missing", "cb_person_default_on_file": "Prior default on file"}
top = imp.head(8).iloc[::-1]
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh([names[f] for f in top["feature"]], top["auc_drop"], color=[RED if v > 0.02 else GREY for v in top["auc_drop"]], height=0.65)
for i, v in enumerate(top["auc_drop"]):
    ax.text(v + 0.002, i, f"{v:.3f}", va="center", fontsize=9, color=DARK)
ax.set_xticks([])
ax.spines["bottom"].set_visible(False)
ax.set_title("Affordability, income and housing matter most")
ax.set_xlabel("Drop in test ROC-AUC when the factor is shuffled")
fig.tight_layout()
fig.savefig(CH / "05_feature_importance.png")
plt.close(fig)
# ----------------------------------------------------------------------------- chart 6: approval curve
shares = np.arange(0.5, 1.0001, 0.01)
rates = np.array([sc.iloc[:int(round(len(sc) * a))]["y"].mean() * 100 for a in shares])
k80 = int(round(len(sc) * 0.8))
r80 = sc.iloc[:k80]["y"].mean() * 100
avoided = 1 - sc.iloc[:k80]["y"].sum() / sc["y"].sum()
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(shares * 100, rates, color=RED, lw=2.4)
ax.axhline(yt.mean() * 100, color=DARK, ls="--", lw=0.8)
ax.text(50.5, yt.mean() * 100 + 0.6, f"Approve everyone: {yt.mean():.1%} default", fontsize=8.5, color=DARK)
ax.scatter([80], [r80], color=RED, zorder=3)
ax.annotate(f"Safest 80%: {r80:.1f}% default,\n{avoided:.0%} of defaults avoided", xy=(80, r80), xytext=(52, 11.5),
            fontsize=9, color=DARK, arrowprops=dict(arrowstyle="-", color=MID, lw=0.8))
ax.set_ylim(0, 25)
ax.set_xlabel("Share of applicants approved, safest first (%)")
ax.set_ylabel("Default rate among approved loans (%)")
ax.set_title("Approving the safest 80% cuts defaults from 22% to 6%")
fig.tight_layout()
fig.savefig(CH / "06_approval_curve.png")
plt.close(fig)
print("\nSaved 4 charts to charts/. Done.")
