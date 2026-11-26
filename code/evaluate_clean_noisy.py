from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT
    / "data"
    / "robustness"
    / "early_features"
    / "early_features_all.csv"
)

OUTPUT_DIR = ROOT / "data" / "robustness" / "clean_noisy_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLUMNS = [
    "x_start", "x_end", "x_mean", "x_std",
    "x_min", "x_max", "x_median", "slope",
    "auc", "v_mean", "v_std", "v_max", "v_min",
    "acc_mean", "acc_std",
    "x_sample_0", "x_sample_1", "x_sample_2",
    "x_sample_3", "x_sample_4",
]

TARGET = "nhan_2_lop"
NOISE_LEVELS = [0, 0.01, 0.05, 0.10, 0.20]
RANDOM_SEED = 42

# =========================================================
# 2. LOAD AND CHECK DATA
# =========================================================

print("Dang doc du lieu...")
df = pd.read_csv(INPUT_FILE)

required_columns = FEATURE_COLUMNS + [TARGET, "seed", "window"]
missing_columns = [c for c in required_columns if c not in df.columns]

if missing_columns:
    raise ValueError(f"Thieu cot du lieu: {missing_columns}")

if df[required_columns].isnull().any().any():
    raise ValueError("Du lieu co gia tri thieu. Hay kiem tra file dau vao.")

seeds = sorted(df["seed"].unique())
windows = sorted(df["window"].unique())

print("Tong so mau:", len(df))
print("So seed:", len(seeds))
print("Cac cua so:", windows)
print("Cac muc nhieu:", NOISE_LEVELS)

# =========================================================
# 3. CLEAN TRAIN - NOISY TEST WITH LEAVE-ONE-SEED-OUT
# =========================================================

results = []

for window in windows:
    print("\n" + "=" * 60)
    print(f"CUA SO QUAN SAT: {window} NAM")
    print("=" * 60)

    window_data = df[df["window"] == window].copy()

    for test_seed in seeds:
        train_data = window_data[window_data["seed"] != test_seed]
        test_data = window_data[window_data["seed"] == test_seed]

        X_train = train_data[FEATURE_COLUMNS].to_numpy(dtype=float)
        y_train = train_data[TARGET].to_numpy()

        X_test_clean = test_data[FEATURE_COLUMNS].to_numpy(dtype=float)
        y_test = test_data[TARGET].to_numpy()

        # Feature-wise noise scale is estimated from TRAINING data only.
        feature_std = np.std(X_train, axis=0, ddof=0)
        feature_std = np.where(feature_std > 0, feature_std, 1.0)

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_SEED + int(test_seed),
            n_jobs=-1,
        )

        # Train exactly once on clean data for this held-out seed/window.
        model.fit(X_train, y_train)

        for noise_level in NOISE_LEVELS:
            # Noise is applied ONLY to the held-out test features.
            rng = np.random.default_rng(
                RANDOM_SEED + int(test_seed) * 1000
                + int(window) * 100 + int(noise_level * 10000)
            )

            if noise_level == 0:
                X_test = X_test_clean.copy()
            else:
                noise = rng.normal(
                    loc=0.0,
                    scale=noise_level * feature_std,
                    size=X_test_clean.shape,
                )
                X_test = X_test_clean + noise

            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]

            accuracy = accuracy_score(y_test, y_pred)
            balanced_acc = balanced_accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average="macro")
            auc = roc_auc_score(y_test, y_prob)

            results.append({
                "window": int(window),
                "test_seed": int(test_seed),
                "noise_level": int(noise_level * 100),
                "n_train": len(train_data),
                "n_test": len(test_data),
                "accuracy": accuracy,
                "balanced_accuracy": balanced_acc,
                "f1_macro": f1,
                "roc_auc": auc,
            })

            print(
                f"Seed {test_seed:>2} | "
                f"Noise {noise_level * 100:>2.0f}% | "
                f"Accuracy={accuracy:.4f} | "
                f"F1={f1:.4f} | AUC={auc:.4f}"
            )

# =========================================================
# 4. SAVE DETAILED RESULTS AND SUMMARY
# =========================================================

results_df = pd.DataFrame(results)

results_file = OUTPUT_DIR / "clean_noisy_results_by_seed.csv"
results_df.to_csv(
    results_file,
    index=False,
    encoding="utf-8-sig",
)

summary = (
    results_df
    .groupby(["window", "noise_level"])[
        ["accuracy", "balanced_accuracy", "f1_macro", "roc_auc"]
    ]
    .agg(["mean", "std"])
)

summary.columns = [
    f"{metric}_{stat}" for metric, stat in summary.columns
]
summary = summary.reset_index()

summary_file = OUTPUT_DIR / "clean_noisy_summary.csv"
summary.to_csv(
    summary_file,
    index=False,
    encoding="utf-8-sig",
)

# =========================================================
# 5. PRINT SUMMARY
# =========================================================

print("\n" + "=" * 85)
print("TONG KET: CLEAN TRAIN - NOISY TEST")
print("=" * 85)

display_columns = [
    "window",
    "noise_level",
    "accuracy_mean",
    "accuracy_std",
    "f1_macro_mean",
    "f1_macro_std",
    "roc_auc_mean",
    "roc_auc_std",
]

print(summary[display_columns].round(4).to_string(index=False))

print("\nDa luu ket qua:")
print(results_file)
print(summary_file)
print("\nHOAN TAT CLEAN TRAIN - NOISY TEST!")
