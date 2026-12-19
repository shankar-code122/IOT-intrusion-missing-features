"""
Data Detectives - IoT intrusion detection under missing network features
Dataset: Edge-IIoTset (ML-EdgeIIoT-dataset (1).csv)

Plan (same as the proposal):
  1. Train a baseline Random Forest on COMPLETE training data (80%).
  2. Make 10%, 30% and 50% of the test values missing (random, repeated for several seeds).
  3. Handle the missing values with: zero fill, median fill, KNN imputation.
  4. Compare accuracy, macro precision, macro recall, macro-F1 and time.
"""
import os
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import precision_recall_fscore_support, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
DATA_PATH = os.environ.get("DATA_PATH", "ML-EdgeIIoT-dataset (1).csv")
OUT_DIR = os.environ.get("OUT_DIR", ".")
SEEDS = [int(s) for s in os.environ.get("SEEDS", "1,2,3").split(",")]
LEVELS = [0.10, 0.30, 0.50]          # share of test values made missing
KNN_POOL = int(os.environ.get("KNN_POOL", "5000"))   # training rows KNN searches
RANDOM_STATE = 42
RARE = ["MITM", "Fingerprinting"]

# Identifier, timestamp, raw-payload / free-text and port columns are removed.
DROP = [
    "frame.time", "ip.src_host", "ip.dst_host",
    "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
    "http.file_data", "http.request.full_uri", "http.request.uri.query",
    "icmp.transmit_timestamp", "tcp.options", "tcp.payload", "mqtt.msg",
    "tcp.srcport", "tcp.dstport", "udp.port",
]

# ----------------------------------------------------------------------------
# 1. Load and clean
# ----------------------------------------------------------------------------
df = pd.read_csv(DATA_PATH, low_memory=False)
print("Raw shape:", df.shape)

y = df["Attack_type"]
X = df.drop(columns=["Attack_type", "Attack_label"] + DROP)   # Attack_label would leak the answer

# text columns -> category codes
for c in X.columns:
    if not pd.api.types.is_numeric_dtype(X[c]):
        X[c] = X[c].astype(str).astype("category").cat.codes

# constant columns carry no information
constant = [c for c in X.columns if X[c].nunique() == 1]
X = X.drop(columns=constant).astype(float)
print(f"Dropped {len(DROP)} identifier/payload/port columns and {len(constant)} constant columns")
print("Features used:", X.shape[1])
print("Constant columns removed:", constant)

# ----------------------------------------------------------------------------
# 2. Split 80:20 (stratified) and train the baseline on complete data
# ----------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
print("Train / test:", len(X_train), len(X_test))

Xtr = X_train.to_numpy()
Xte = X_test.to_numpy()

t0 = time.time()
rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(Xtr, y_train)
print(f"Random Forest trained in {time.time() - t0:.1f}s")

# ----------------------------------------------------------------------------
# 3. Imputers (all fitted on TRAINING data only)
# ----------------------------------------------------------------------------
median_imp = SimpleImputer(strategy="median").fit(Xtr)

scaler = StandardScaler().fit(Xtr)
pool = X_train.sample(KNN_POOL, random_state=RANDOM_STATE).to_numpy()
knn_imp = KNNImputer(n_neighbors=5).fit(scaler.transform(pool))


def impute(method, Xm):
    if method == "Zero fill":
        return np.nan_to_num(Xm, nan=0.0)
    if method == "Median fill":
        return median_imp.transform(Xm)
    if method == "KNN imputation":
        return scaler.inverse_transform(knn_imp.transform(scaler.transform(Xm)))
    raise ValueError(method)


def evaluate(Xin, t_impute):
    t = time.time()
    pred = rf.predict(Xin)
    t_pred = time.time() - t
    p, r, f, _ = precision_recall_fscore_support(
        y_test, pred, average="macro", zero_division=0)
    rare = recall_score(y_test, pred, labels=RARE, average=None, zero_division=0)
    return {
        "accuracy": float((pred == y_test.to_numpy()).mean()),
        "precision_macro": p, "recall_macro": r, "f1_macro": f,
        "mitm_recall": rare[0], "fingerprinting_recall": rare[1],
        "time_s": t_impute + t_pred,
    }


# ----------------------------------------------------------------------------
# 4. Baseline and missing-feature experiments
# ----------------------------------------------------------------------------
rows = []
base = evaluate(Xte, 0.0)
rows.append({"seed": 0, "missing": 0.0, "method": "Baseline (complete data)", **base})
print("\nBASELINE", {k: round(v, 4) for k, v in base.items()})

for seed in SEEDS:
    rng = np.random.default_rng(seed)
    for level in LEVELS:
        mask = rng.random(Xte.shape) < level          # same mask for all 3 methods
        Xm = Xte.copy()
        Xm[mask] = np.nan
        for method in ["Zero fill", "Median fill", "KNN imputation"]:
            t = time.time()
            Xi = impute(method, Xm)
            t_imp = time.time() - t
            res = evaluate(Xi, t_imp)
            rows.append({"seed": seed, "missing": level, "method": method, **res})
            print(f"seed={seed} missing={int(level*100):>2}% {method:<15} "
                  f"acc={res['accuracy']:.4f} macroF1={res['f1_macro']:.4f} "
                  f"({t_imp:.1f}s impute)", flush=True)

results = pd.DataFrame(rows)
os.makedirs(OUT_DIR, exist_ok=True)
results.to_csv(os.path.join(OUT_DIR, "results_raw.csv"), index=False)

summary = (results[results.method != "Baseline (complete data)"]
           .groupby(["missing", "method"])
           [["accuracy", "precision_macro", "recall_macro", "f1_macro",
             "mitm_recall", "fingerprinting_recall", "time_s"]]
           .agg(["mean", "std"]))
summary.to_csv(os.path.join(OUT_DIR, "results_summary.csv"))
print("\nSUMMARY (mean over seeds)")
print(summary.xs("mean", axis=1, level=1).round(4).to_string())

# ----------------------------------------------------------------------------
# 5. Chart: macro-F1 against the share of missing values
# ----------------------------------------------------------------------------
import matplotlib
matplotlib.use(os.environ.get("MPL_BACKEND", matplotlib.get_backend()))
import matplotlib.pyplot as plt

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = {                         # fixed colour order, one marker shape each
    "Zero fill":      ("#257de0", "o"),
    "Median fill":    ("#f47230", "s"),
    "KNN imputation": ("#00b894", "^"),
}

mean = (results[results.method.isin(SERIES)]
        .groupby(["method", "missing"])["f1_macro"].mean().unstack())
base_f1 = float(results.loc[results.method.str.startswith("Baseline"), "f1_macro"].iloc[0])
xs = [0] + [int(l * 100) for l in LEVELS]

best_at_max = mean[LEVELS[-1]].idxmax()
CHART_TITLE = (f"Even the best fix loses {base_f1 - mean.loc[best_at_max, LEVELS[-1]]:.2f} macro-F1 "
               f"when {int(LEVELS[-1]*100)}% of values are missing")


fig, ax = plt.subplots(figsize=(8.4, 5.0), dpi=200)
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
ax.grid(axis="y", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(AXIS)

ends = []
for name, (colour, marker) in SERIES.items():
    ys = [base_f1] + [mean.loc[name, l] for l in LEVELS]
    ax.plot(xs, ys, color=colour, linewidth=2, marker=marker, markersize=8,
            markeredgecolor="white", markeredgewidth=1.5, label=name, zorder=3)
    ends.append((ys[-1], name))

# direct labels at the line ends (nudged apart if they would touch)
ends.sort()
label_y, gap = [], 0.028
for y, name in ends:
    if label_y and y - label_y[-1] < gap:
        y = label_y[-1] + gap
    label_y.append(y)
for (y_true, name), y_lab in zip(ends, label_y):
    ax.annotate(f"{name}  {y_true:.2f}", xy=(xs[-1], y_true), xytext=(xs[-1] + 1.6, y_lab),
                color=INK, fontsize=10, va="center", annotation_clip=False)

ax.axhline(base_f1, color=INK2, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
ax.text(0.6, base_f1 + 0.012, f"Baseline, no missing values: {base_f1:.2f}",
        color=INK2, fontsize=9.5, va="bottom")

ax.set_xticks(xs)
ax.set_xticklabels(["0%", "10%", "30%", "50%"], color=INK2)
ax.set_xlim(-2, 50)
ax.set_ylim(max(0, min(mean.min()) - 0.08), 1.0)
ax.tick_params(colors=INK2, length=0)
ax.set_xlabel("Share of test values made missing", color=INK2, fontsize=10.5, labelpad=8)
ax.set_ylabel("Macro-F1", color=INK2, fontsize=10.5, labelpad=8)
ax.set_title(CHART_TITLE, loc="left", color=INK, fontsize=13, fontweight="bold", pad=22)
ax.text(0, 1.03, f"Random Forest trained on complete data; mean of {len(SEEDS)} random runs; "
        f"Edge-IIoTset, 15 classes", transform=ax.transAxes, color=INK2, fontsize=9.5)
leg = ax.legend(loc="lower left", frameon=False, fontsize=10, labelcolor=INK)
fig.subplots_adjust(right=0.78, left=0.09, bottom=0.14, top=0.86)
fig.savefig(os.path.join(OUT_DIR, "macro_f1_vs_missing.png"), dpi=200, facecolor="white")
try:
    plt.show()
except Exception:
    pass
print("Saved chart to", os.path.join(OUT_DIR, "macro_f1_vs_missing.png"))
