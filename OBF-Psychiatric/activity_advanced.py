"""
OBF-Psychiatric advanced pipeline:
- Adds nonparametric circadian rhythm features (L5, M10, relative amplitude,
  interdaily stability IS, intradaily variability IV) + sleep/wake proxies
- Evaluates at both hourly and person level (GroupKFold / LOOCV by person)
"""
import os
import glob
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, roc_auc_score)

RNG = 42
np.random.seed(RNG)
BASE = os.path.join(os.getcwd(), "OBF-Psychiatric", "OBF-Psychiatric Dataset")

# ---------------------------------------------------------------- LOAD
rows = []
for grp, label in [("schizophrenia", 1), ("control", 0)]:
    for fp in sorted(glob.glob(os.path.join(BASE, grp, "*.csv"))):
        person = os.path.basename(fp)[:-4]
        df = pd.read_csv(fp)
        df["person"] = person
        df["group"] = label
        rows.append(df)
raw = pd.concat(rows, ignore_index=True)
raw["timestamp"] = pd.to_datetime(raw["timestamp"], errors="coerce")
raw = raw.dropna(subset=["timestamp", "activity"])
raw = raw[raw["activity"] >= 0].drop_duplicates(subset=["person", "timestamp"])
raw["date"] = raw["timestamp"].dt.date
raw["hour_of_day"] = raw["timestamp"].dt.hour
raw["minute_of_day"] = raw["timestamp"].dt.hour * 60 + raw["timestamp"].dt.minute
print(f"Loaded {len(raw):,} minutes, {raw['person'].nunique()} people")

# ------------------------------------------------- CIRCULADIAN DAY FEATURES
print("\nComputing day-level rhythm features (L5, M10, RA, day/night, inactivity)...")

def per_day_features(g):
    g = g.sort_values("minute_of_day").reset_index(drop=True)
    act = g["activity"].to_numpy(float)
    n = len(act)
    if n < 300:
        return pd.Series({"l5": np.nan, "m10": np.nan, "ra": np.nan,
                          "day_mean": np.nan, "night_mean": np.nan,
                          "longest_zero_run": np.nan})
    # L5 / M10 via 5h and 10h rolling means within the day
    s = pd.Series(act)
    r5 = s.rolling(min(300, n), min_periods=1).mean()
    r10 = s.rolling(min(600, n), min_periods=1).mean()
    l5 = r5.min()
    m10 = r10.max()
    ra = (m10 - l5) / (m10 + l5 + 1e-9)
    hours = g["hour_of_day"].to_numpy()
    night_mask = (hours >= 23) | (hours < 7)
    day_mask = (hours >= 7) & (hours < 23)
    day_mean = act[day_mask].mean() if day_mask.any() else np.nan
    night_mean = act[night_mask].mean() if night_mask.any() else np.nan
    # longest consecutive inactivity (activity == 0)
    zero = (act == 0).astype(int)
    longest = 0; cur = 0
    for z in zero:
        cur = cur + 1 if z else 0
        longest = max(longest, cur)
    return pd.Series({"l5": l5, "m10": m10, "ra": ra,
                      "day_mean": day_mean, "night_mean": night_mean,
                      "longest_zero_run": longest})

day_feats = raw.groupby(["person", "date"]).apply(per_day_features).reset_index()
print(f"Day-level rows: {len(day_feats):,}")

# ------------------------------------------------- PERSON-LEVEL IS / IV
print("Computing person-level IS / IV ...")
def person_rhythm(g):
    g = g.sort_values("timestamp").reset_index(drop=True)
    x = g["activity"].to_numpy(float)
    N = len(x)
    pbar = x.mean()
    var = np.sum((x - pbar) ** 2)
    if var == 0 or N < 2:
        return pd.Series({"is": np.nan, "iv": np.nan})
    hourly = g.groupby(g["timestamp"].dt.floor("h"))["activity"].mean().to_numpy()
    is_ = N * np.sum((hourly - pbar) ** 2) / (60.0 * var)
    diff = np.sum(np.diff(x) ** 2)
    iv = N * diff / ((N - 1) * var)
    return pd.Series({"is": is_, "iv": iv})

person_feats = raw.groupby("person").apply(person_rhythm).reset_index()
print(f"Person-level rows: {len(person_feats):,}")

# ---------------------------------------------- HOURLY DATASET (enriched)
raw["hour_floor"] = raw["timestamp"].dt.floor("h")
hourly = (raw.groupby(["person", "group", "hour_floor"])
            .agg(count=("activity", "count"),
                 mean=("activity", "mean"),
                 std=("activity", "std"),
                 min=("activity", "min"),
                 max=("activity", "max"),
                 median=("activity", "median"),
                 q25=("activity", lambda s: s.quantile(0.25)),
                 q75=("activity", lambda s: s.quantile(0.75)),
                 pct_zero=("activity", lambda s: (s == 0).mean() * 100),
                 hour_of_day=("hour_of_day", "first"),
                 weekday=("timestamp", lambda s: s.dt.weekday.iloc[0]))
            .reset_index())
hourly["date"] = hourly["hour_floor"].dt.date
hourly = hourly[hourly["count"] >= 50]
hourly = hourly.merge(day_feats, on=["person", "date"], how="left")
hourly = hourly.merge(person_feats, on="person", how="left")
hourly = hourly.dropna(subset=num_cols if "num_cols" in dir() else [])
print(f"Enriched hourly rows: {len(hourly):,}")
hourly.to_csv("hourly_features_enriched.csv", index=False)
print("Saved -> hourly_features_enriched.csv")

# ------------------------------------------------------- EDA
sns.set_theme(style="whitegrid", palette="Set2")
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
fig.suptitle("Circadian rhythm features by group", fontsize=13)
for ax, col in zip(axes, ["l5", "m10", "ra"]):
    sns.boxplot(data=day_feats.merge(person_feats, on="person")
                       .merge(raw[["person", "group"]].drop_duplicates(), on="person"),
                x="group", y=col, hue="group", ax=ax, legend=False)
    ax.set_xticks([0, 1], ["control", "schizophrenia"])
    ax.set_title(col.upper() + (" (relative amplitude)" if col == "ra" else ""))
plt.tight_layout()
plt.savefig("eda_obf_rhythm_features.png", dpi=110)
print("Saved -> eda_obf_rhythm_features.png")

day_grp = (day_feats.merge(person_feats, on="person")
                    .merge(raw[["person", "group"]].drop_duplicates(), on="person"))
print("\nEffect sizes (Cohen's d) of circadian features:")
for col in ["l5", "m10", "ra", "day_mean", "night_mean", "longest_zero_run", "is", "iv"]:
    a = day_grp.loc[day_grp["group"] == 0, col].dropna()
    b = day_grp.loc[day_grp["group"] == 1, col].dropna()
    if len(a) > 1 and len(b) > 1:
        sp = np.sqrt((a.std() ** 2 + b.std() ** 2) / 2)
        d = (a.mean() - b.mean()) / sp
        print(f"  {col:18s} ctrl={a.mean():9.3f}  sz={b.mean():9.3f}  d={d:+.3f}")

# --------------------------------------------- MODELLING (hourly level)
print("\n" + "=" * 70)
print("HOURLY-LEVEL MODELLING (enriched features)")
print("=" * 70)
num_cols = ["count", "mean", "std", "min", "max", "median", "q25", "q75",
            "pct_zero", "l5", "m10", "ra", "day_mean", "night_mean",
            "longest_zero_run", "is", "iv"]
cat_cols = ["hour_of_day", "weekday"]
hourly = hourly.dropna(subset=num_cols).copy()
X = hourly[num_cols + cat_cols]
y = hourly["group"]
groups = hourly["person"]

pre = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])
models = {
    "Logistic Regression": Pipeline([("pre", pre), ("m", LogisticRegression(
        max_iter=3000, class_weight="balanced", random_state=RNG))]),
    "Random Forest": Pipeline([("pre", pre), ("m", RandomForestClassifier(
        n_estimators=400, min_samples_leaf=5, class_weight="balanced",
        random_state=RNG, n_jobs=-1))]),
}
gkf = GroupKFold(n_splits=5)
oof = {}
for name, model in models.items():
    accs, baccs, f1s, aucs = [], [], [], []
    t, p = [], []
    for tr, te in gkf.split(X, y, groups):
        model.fit(X.iloc[tr], y.iloc[tr])
        pred = model.predict(X.iloc[te])
        proba = model.predict_proba(X.iloc[te])[:, 1]
        accs.append(accuracy_score(y.iloc[te], pred))
        baccs.append(balanced_accuracy_score(y.iloc[te], pred))
        f1s.append(f1_score(y.iloc[te], pred))
        aucs.append(roc_auc_score(y.iloc[te], proba))
        t.append(y.iloc[te].to_numpy()); p.append(pred)
    t, p = np.concatenate(t), np.concatenate(p)
    oof[name] = (t, p)
    print(f"{name}: acc={np.mean(accs):.3f} bacc={np.mean(baccs):.3f} "
          f"f1={np.mean(f1s):.3f} auc={np.mean(aucs):.3f}")
    print(f"   confusion (ctrl,sz) x (pred ctrl, pred sz):")
    print(f"   {pd.crosstab(pd.Series(t, name='true'), pd.Series(p, name='pred')).to_string()}")
    print(f"   predicted SZ hours: {(p == 1).sum():,}  predicted control hours: {(p == 0).sum():,}")

# --------------------------------------------- MODELLING (person level)
print("\n" + "=" * 70)
print("PERSON-LEVEL MODELLING (Leave-One-Person-Out)")
print("=" * 70)
person_level = hourly.groupby("person").mean(numeric_only=True).reset_index()
person_level["group"] = hourly.groupby("person")["group"].first().values
person_level = person_level[num_cols + ["person", "group"]]
pX = person_level[num_cols]
py = person_level["group"]
logo = LeaveOneGroupOut()
num_pre = ColumnTransformer([("num", StandardScaler(), num_cols)])
person_models = {
    "Logistic Regression": Pipeline([("pre", num_pre), ("m", LogisticRegression(
        max_iter=3000, class_weight="balanced", random_state=RNG))]),
    "Random Forest": Pipeline([("pre", num_pre), ("m", RandomForestClassifier(
        n_estimators=400, min_samples_leaf=2, class_weight="balanced",
        random_state=RNG, n_jobs=-1))]),
}
print("\n--- LOOCV (Leave-One-Person-Out), metrics on accumulated OOF predictions ---")
for name, model in person_models.items():
    t, p, prob = [], [], []
    for tr, te in logo.split(pX, py, person_level["person"]):
        model.fit(pX.iloc[tr], py.iloc[tr])
        t.append(py.iloc[te].to_numpy())
        p.append(model.predict(pX.iloc[te]))
        prob.append(model.predict_proba(pX.iloc[te])[:, 1])
    t, p, prob = np.concatenate(t), np.concatenate(p), np.concatenate(prob)
    print(f"{name}: acc={accuracy_score(t, p):.3f} "
          f"bacc={balanced_accuracy_score(t, p):.3f} "
          f"f1={f1_score(t, p):.3f} auc={roc_auc_score(t, prob):.3f}  (n={len(t)})")

print("\n--- GroupKFold(5) at person level ---")
gkf_p = GroupKFold(n_splits=5)
for name, model in person_models.items():
    accs, baccs, f1s, aucs = [], [], [], []
    for tr, te in gkf_p.split(pX, py, person_level["person"]):
        model.fit(pX.iloc[tr], py.iloc[tr])
        pred = model.predict(pX.iloc[te])
        proba = model.predict_proba(pX.iloc[te])[:, 1]
        accs.append(accuracy_score(py.iloc[te], pred))
        baccs.append(balanced_accuracy_score(py.iloc[te], pred))
        f1s.append(f1_score(py.iloc[te], pred))
        aucs.append(roc_auc_score(py.iloc[te], proba))
    print(f"{name}: acc={np.mean(accs):.3f} bacc={np.mean(baccs):.3f} "
          f"f1={np.mean(f1s):.3f} auc={np.mean(aucs):.3f}  (n={len(py)})")

person_level.to_csv("person_level_features.csv", index=False)
print("Saved -> person_level_features.csv")
print("\nDone.")
