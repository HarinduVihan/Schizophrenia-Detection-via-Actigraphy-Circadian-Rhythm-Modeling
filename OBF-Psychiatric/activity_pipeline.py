"""
OBF-Psychiatric: Schizophrenia vs Healthy Control pipeline
- Loads raw minute-level actigraphy for schizophrenia + control groups
- Builds hourly aggregated features (per person-hour)
- EDA visualisations
- Trains Logistic Regression + Random Forest with GroupKFold (by person)
"""
import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)

RNG = 42
np.random.seed(RNG)
BASE = os.path.join(os.getcwd(), "OBF-Psychiatric", "OBF-Psychiatric Dataset")

# ---------------------------------------------------------------- 1. LOAD
print("=" * 70)
print("STEP 1: Loading raw minute-level files")
print("=" * 70)

rows = []
for grp, label in [("schizophrenia", 1), ("control", 0)]:
    for fp in sorted(glob.glob(os.path.join(BASE, grp, "*.csv"))):
        person = os.path.basename(fp)[:-4]
        df = pd.read_csv(fp)
        df["person"] = person
        df["group"] = label
        df["group_name"] = "schizophrenia" if label == 1 else "control"
        rows.append(df)
raw = pd.concat(rows, ignore_index=True)
print(f"Total minute-level rows: {len(raw):,}")
print(f"People: {raw['person'].nunique()}  "
      f"(SZ={raw[raw.group==1].person.nunique()}, "
      f"CTRL={raw[raw.group==0].person.nunique()})")
print(f"Columns: {list(raw.columns)}")

# ---------------------------------------------------------------- 2. CLEAN
print("\n" + "=" * 70)
print("STEP 2: Cleaning")
print("=" * 70)
before = len(raw)
raw["timestamp"] = pd.to_datetime(raw["timestamp"], errors="coerce")
raw = raw.dropna(subset=["timestamp", "activity"])
raw = raw[raw["activity"] >= 0]
raw = raw.drop_duplicates(subset=["person", "timestamp"])
after = len(raw)
print(f"Rows before: {before:,}  after cleaning: {after:,}  "
      f"removed: {before - after:,} ({(before-after)/before*100:.2f}%)")
print(f"Missing activity handled: {raw['activity'].isna().sum():,} remaining")

# ---------------------------------------------------------------- 3. FEATURES
print("\n" + "=" * 70)
print("STEP 3: Hourly feature engineering")
print("=" * 70)

raw["hour_floor"] = raw["timestamp"].dt.floor("h")
raw["hour_of_day"] = raw["timestamp"].dt.hour
raw["weekday"] = raw["timestamp"].dt.weekday
raw["is_zero"] = (raw["activity"] == 0).astype(int)

agg = {
    "count": ("activity", "count"),
    "mean": ("activity", "mean"),
    "std": ("activity", "std"),
    "min": ("activity", "min"),
    "max": ("activity", "max"),
    "median": ("activity", "median"),
    "q25": ("activity", lambda s: s.quantile(0.25)),
    "q75": ("activity", lambda s: s.quantile(0.75)),
    "pct_zero": ("is_zero", "mean"),
    "hour_of_day": ("hour_of_day", "first"),
    "weekday": ("weekday", "first"),
}
hourly = raw.groupby(["person", "group", "hour_floor"]).agg(**agg).reset_index()
hourly["pct_zero"] = hourly["pct_zero"] * 100
hourly["group_name"] = hourly["group"].map({1: "schizophrenia", 0: "control"})

# keep only complete hours (60 minutes recorded) to reduce partial-hour noise
hourly = hourly[hourly["count"] >= 50].copy()
print(f"Hourly rows: {len(hourly):,}")
print(f"  per group: {hourly['group'].value_counts().to_dict()}")
print(f"  people: SZ={hourly[hourly.group==1].person.nunique()}, "
      f"CTRL={hourly[hourly.group==0].person.nunique()}")

# save clean artefact
out_csv = "hourly_features.csv"
hourly.drop(columns=["hour_floor"]).to_csv(out_csv, index=False)
print(f"Saved hourly dataset -> {out_csv}")

# ---------------------------------------------------------------- 4. EDA
print("\n" + "=" * 70)
print("STEP 4: EDA visualisations")
print("=" * 70)
sns.set_theme(style="whitegrid", palette="Set2")
fig = plt.figure(figsize=(13, 9))
gs = fig.add_gridspec(2, 2)

# (a) circadian rhythm
ax = fig.add_subplot(gs[0, 0])
rhythm = hourly.groupby(["hour_of_day", "group_name"])["mean"].mean().reset_index()
sns.lineplot(data=rhythm, x="hour_of_day", y="mean", hue="group_name", marker="o", ax=ax)
ax.set_title("Circadian rhythm: mean activity by hour of day")
ax.set_xlabel("Hour of day (0-23)")
ax.set_ylabel("Mean activity count")

# (b) activity distribution by group
ax = fig.add_subplot(gs[0, 1])
sns.histplot(data=hourly, x="mean", hue="group_name", element="step",
             common_norm=False, stat="density", kde=True, ax=ax)
ax.set_title("Distribution of hourly mean activity by group")
ax.set_xlabel("Hourly mean activity")

# (c) pct_zero (stillness) by group
ax = fig.add_subplot(gs[1, 0])
sns.histplot(data=hourly, x="pct_zero", hue="group_name", element="step",
             common_norm=False, stat="density", kde=True, ax=ax)
ax.set_title("Distribution of % still minutes (activity=0) by group")
ax.set_xlabel("% zero-activity minutes in hour")

# (d) day/night comparison
ax = fig.add_subplot(gs[1, 1])
hourly["phase"] = np.where(hourly["hour_of_day"].between(7, 22), "day (7-22h)", "night (23-6h)")
sns.boxplot(data=hourly, x="phase", y="mean", hue="group_name", ax=ax)
ax.set_title("Hourly activity: day vs night by group")
ax.set_ylabel("Mean activity")

plt.tight_layout()
plt.savefig("eda_obf_overview.png", dpi=110)
print("Saved -> eda_obf_overview.png")

# 24h heatmap
pivot = hourly.pivot_table(index="hour_of_day", columns="group_name",
                           values="mean", aggfunc="mean")
fig, ax = plt.subplots(figsize=(10, 4))
pivot.plot(marker="o", ax=ax)
ax.set_title("Mean activity profile across the day")
ax.set_xlabel("Hour of day")
ax.set_ylabel("Mean activity")
plt.tight_layout()
plt.savefig("eda_obf_rhythm.png", dpi=110)
print("Saved -> eda_obf_rhythm.png")

# correlation matrix of features
corr_cols = ["mean", "std", "min", "max", "median", "q25", "q75", "pct_zero"]
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(hourly[corr_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, ax=ax)
ax.set_title("Feature correlation")
plt.tight_layout()
plt.savefig("eda_obf_corr.png", dpi=110)
print("Saved -> eda_obf_corr.png")

# effect sizes
print("\nEffect sizes (Cohen's d) at hourly level:")
for col in corr_cols:
    a = hourly.loc[hourly.group == 0, col].dropna()
    b = hourly.loc[hourly.group == 1, col].dropna()
    sp = np.sqrt((a.std() ** 2 + b.std() ** 2) / 2)
    d = (a.mean() - b.mean()) / sp
    print(f"  {col:9s}  control={a.mean():8.3f}  sz={b.mean():8.3f}  d={d:+.3f}")

# ---------------------------------------------------------------- 5. MODELS
print("\n" + "=" * 70)
print("STEP 5: Modelling (GroupKFold by person)")
print("=" * 70)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

num_cols = ["count", "mean", "std", "min", "max", "median", "q25", "q75", "pct_zero"]
cat_cols = ["hour_of_day", "weekday"]

# drop rows with NaN features (e.g. std of a constant hour)
hourly = hourly.dropna(subset=num_cols).copy()

X = hourly[num_cols + cat_cols].copy()
y = hourly["group"]
groups = hourly["person"]

pre = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

models = {
    "Logistic Regression": Pipeline([
        ("pre", pre),
        ("m", LogisticRegression(max_iter=3000, class_weight="balanced",
                                 random_state=RNG)),
    ]),
    "Random Forest": Pipeline([
        ("pre", pre),
        ("m", RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5, class_weight="balanced",
            random_state=RNG, n_jobs=-1)),
    ]),
}
gkf = GroupKFold(n_splits=5)

results = {}
for name, model in models.items():
    accs, baccs, f1s, aucs = [], [], [], []
    cms = np.zeros((2, 2))
    for tr, te in gkf.split(X, y, groups):
        model.fit(X.iloc[tr], y.iloc[tr])
        pred = model.predict(X.iloc[te])
        proba = model.predict_proba(X.iloc[te])[:, 1]
        accs.append(accuracy_score(y.iloc[te], pred))
        baccs.append(balanced_accuracy_score(y.iloc[te], pred))
        f1s.append(f1_score(y.iloc[te], pred))
        aucs.append(roc_auc_score(y.iloc[te], proba))
        cms += confusion_matrix(y.iloc[te], pred)
    results[name] = {
        "accuracy": np.mean(accs), "balanced_acc": np.mean(baccs),
        "f1": np.mean(f1s), "auc": np.mean(aucs),
        "confusion": cms,
    }
    print(f"\n{name}:")
    print(f"  Accuracy       = {np.mean(accs):.3f} +/- {np.std(accs):.3f}")
    print(f"  Balanced Acc   = {np.mean(baccs):.3f}")
    print(f"  F1 (SZ)        = {np.mean(f1s):.3f}")
    print(f"  ROC AUC        = {np.mean(aucs):.3f}")
    print(f"  Confusion (rows=true: [ctrl, sz]):\n{cms.astype(int)}")

# feature importance (RF) + coefficients (LR)
rf = models["Random Forest"].fit(X, y)
imp = pd.Series(rf.named_steps["m"].feature_importances_,
                index=pre.get_feature_names_out()).sort_values(ascending=False)
print("\nRandom Forest feature importances:")
print(imp.round(3).head(15).to_string())

lr = models["Logistic Regression"].fit(X, y)
coef = pd.Series(lr.named_steps["m"].coef_[0],
                 index=pre.get_feature_names_out()).sort_values()
print("\nLogistic Regression coefficients (scaled, top/bottom):")
print(coef.round(3).head(5).to_string())
print(coef.round(3).tail(5).to_string())

print("\nPipeline complete.")
