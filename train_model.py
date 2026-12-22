from pathlib import Path
import joblib, numpy as np, pandas as pd, sklearn
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import mean_absolute_error, fbeta_score, recall_score, precision_score, confusion_matrix

CUTOFF, SEED = 100, 42
FEATURES = ["hr", "weekday", "holiday", "workingday", "mnth", "temp_c", "humidity"]

df = pd.read_csv("data/hour.csv")
df.info()
print(df.isna().sum(), "\nDuplicated:", df.duplicated().sum(), "\nRows before:", len(df))
df = df.drop_duplicates().sort_values(["dteday", "hr"]).reset_index(drop=True)
df["temp_c"] = df.temp * 41
df["humidity"] = df.hum * 100
print("Zero-humidity rows:", (df.humidity == 0).sum(), df.loc[df.humidity == 0, "dteday"].unique())
df.loc[df.humidity == 0, "humidity"] = np.nan   # sensor fault, imputed inside pipeline
print("Rows after:", len(df))

X, qty = df[FEATURES], df.cnt
y = (qty >= CUTOFF).astype(int)
a, b = int(.6 * len(df)), int(.8 * len(df))
tr, va, te = slice(0, a), slice(a, b), slice(b, None)   # time order
for name, s in [("train", tr), ("val", va), ("test", te)]:
    print(name, len(y[s]), y[s].value_counts().to_dict(), df.dteday[s].iloc[0], df.dteday[s].iloc[-1])
print(df[tr].groupby("hr").cnt.mean().round().to_string())

prep = lambda scale, m: make_pipeline(SimpleImputer(strategy="median"), *([StandardScaler()] if scale else []), m)
reg = prep(False, LinearRegression()).fit(X[tr], qty[tr])
base = mean_absolute_error(qty[va], np.full(len(qty[va]), qty[tr].median()))
print(f"VAL MAE linear {mean_absolute_error(qty[va], reg.predict(X[va])):.1f} baseline {base:.1f}")

models = {
    "Logistic Regression": prep(True, LogisticRegression(C=1, class_weight="balanced", max_iter=1000)),
    "Decision Tree": prep(False, DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, class_weight="balanced", random_state=SEED)),
    "Random Forest": prep(False, RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced", random_state=SEED)),
    "SVM": prep(True, SVC(C=1, kernel="rbf", class_weight="balanced")),
}
scores = {}
for n, m in models.items():
    p = m.fit(X[tr], y[tr]).predict(X[va])
    scores[n] = fbeta_score(y[va], p, beta=2)
    print(f"{n}: F2 {scores[n]:.3f} recall {recall_score(y[va], p):.3f} precision {precision_score(y[va], p):.3f}")
best = max(scores, key=scores.get)
clf = models[best]

p = clf.predict(X[te])
print("CHOSEN", best)
print(f"TEST MAE {mean_absolute_error(qty[te], reg.predict(X[te])):.1f} baseline {mean_absolute_error(qty[te], np.full(len(qty[te]), qty[tr].median())):.1f}")
print(f"TEST F2 {fbeta_score(y[te], p, beta=2):.3f} recall {recall_score(y[te], p):.3f} precision {precision_score(y[te], p):.3f}")
print(confusion_matrix(y[te], p))

Path("model").mkdir(exist_ok=True)
joblib.dump({"reg": reg, "clf": clf, "features": FEATURES, "cutoff": CUTOFF, "units": "bicycles per hour",
             "labels": {0: "No alert: demand likely below capacity", 1: "ALERT: demand may reach capacity"},
             "clf_name": best}, "model/models.joblib", compress=3)
