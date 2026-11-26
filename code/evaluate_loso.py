
from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score
)

# ==========================================
# 1. THIET LAP
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "data" / "robustness" /
    "early_features" / "early_features_all.csv"
)

OUTPUT_DIR = ROOT / "data" / "robustness" / "loso_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLUMNS = [
    "x_start", "x_end", "x_mean", "x_std",
    "x_min", "x_max", "x_median", "slope",
    "auc", "v_mean", "v_std", "v_max", "v_min",
    "acc_mean", "acc_std",
    "x_sample_0", "x_sample_1", "x_sample_2",
    "x_sample_3", "x_sample_4"
]

TARGET = "nhan_2_lop"

# ==========================================
# 2. DOC DU LIEU
# ==========================================

print("Dang doc du lieu...")

df = pd.read_csv(INPUT_FILE)

seeds = sorted(df["seed"].unique())
windows = sorted(df["window"].unique())

print("Tong so mau:", len(df))
print("So seed:", len(seeds))
print("Cac cua so:", windows)
print("So dac trung:", len(FEATURE_COLUMNS))

# ==========================================
# 3. LEAVE-ONE-SEED-OUT
# ==========================================

results = []

for window in windows:

    print("\n" + "=" * 55)
    print(f"CUA SO QUAN SAT: {window} NAM")
    print("=" * 55)

    window_data = df[df["window"] == window].copy()

    for test_seed in seeds:

        train_data = window_data[
            window_data["seed"] != test_seed
        ]

        test_data = window_data[
            window_data["seed"] == test_seed
        ]

        X_train = train_data[FEATURE_COLUMNS]
        y_train = train_data[TARGET]

        X_test = test_data[FEATURE_COLUMNS]
        y_test = test_data[TARGET]

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42 + int(test_seed),
            n_jobs=-1
        )

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, y_pred)
        balanced_acc = balanced_accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="macro")
        auc = roc_auc_score(y_test, y_prob)

        results.append({
            "window": window,
            "test_seed": test_seed,
            "n_train": len(train_data),
            "n_test": len(test_data),
            "accuracy": accuracy,
            "balanced_accuracy": balanced_acc,
            "f1_macro": f1,
            "roc_auc": auc
        })

        print(
            f"Seed {test_seed}: "
            f"Accuracy={accuracy:.4f}, "
            f"F1={f1:.4f}, "
            f"AUC={auc:.4f}"
        )

# ==========================================
# 4. LUU KET QUA
# ==========================================

results_df = pd.DataFrame(results)

results_file = OUTPUT_DIR / "loso_results_by_seed.csv"
results_df.to_csv(
    results_file,
    index=False,
    encoding="utf-8-sig"
)

summary = (
    results_df
    .groupby("window")[
        ["accuracy", "balanced_accuracy", "f1_macro", "roc_auc"]
    ]
    .agg(["mean", "std"])
)

summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in summary.columns
]

summary = summary.reset_index()

summary_file = OUTPUT_DIR / "loso_summary.csv"
summary.to_csv(
    summary_file,
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 5. IN TONG KET
# ==========================================

print("\n" + "=" * 65)
print("KET QUA LEAVE-ONE-SEED-OUT")
print("=" * 65)

print(
    summary[
        [
            "window",
            "accuracy_mean",
            "accuracy_std",
            "f1_macro_mean",
            "f1_macro_std",
            "roc_auc_mean",
            "roc_auc_std"
        ]
    ].round(4).to_string(index=False)
)

print("\nDa luu:")
print(results_file)
print(summary_file)

print("\nHOAN TAT LOSO!")
