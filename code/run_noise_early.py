import pathlib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "robustness" / "early_features"
OUTPUT_DIR = ROOT / "data" / "robustness" / "noise_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = range(10)
WINDOWS = [2, 5, 8, 12]
NOISE_LEVELS = [0, 0.01, 0.05, 0.10, 0.20]

results = []

for window in WINDOWS:
    for seed in SEEDS:

        print(f"\nCửa sổ {window} năm - Seed {seed}")

        file = DATA_DIR / f"early_features_{window}y_seed_{seed}.csv"
        df = pd.read_csv(file)

        feature_cols = [
            c for c in df.columns
            if c not in ["nhan_2_lop", "seed"]
        ]

        X = df[feature_cols].to_numpy(dtype=float)
        y = df["nhan_2_lop"].to_numpy()

        # Độ lệch chuẩn riêng của từng đặc trưng
        feature_std = X.std(axis=0)
        feature_std[feature_std == 0] = 1

        for noise_level in NOISE_LEVELS:

            rng = np.random.default_rng(
                seed * 1000 + window * 10 + int(noise_level * 100)
            )

            noise = rng.normal(
                loc=0,
                scale=noise_level * feature_std,
                size=X.shape
            )

            X_noisy = X + noise

            model = RandomForestClassifier(
                n_estimators=100,
                random_state=seed,
                class_weight="balanced",
                n_jobs=-1
            )

            cv = StratifiedKFold(
                n_splits=5,
                shuffle=True,
                random_state=seed
            )

            scoring = {
                "accuracy": "accuracy",
                "f1_macro": "f1_macro",
                "roc_auc": "roc_auc"
            }

            scores = cross_validate(
                model,
                X_noisy,
                y,
                cv=cv,
                scoring=scoring,
                n_jobs=1
            )

            result = {
                "window": window,
                "seed": seed,
                "noise": noise_level,
                "accuracy": scores["test_accuracy"].mean(),
                "f1_macro": scores["test_f1_macro"].mean(),
                "roc_auc": scores["test_roc_auc"].mean()
            }

            results.append(result)

            print(
                f"  Noise {noise_level:.0%}: "
                f"Accuracy={result['accuracy']:.4f}, "
                f"F1={result['f1_macro']:.4f}, "
                f"AUC={result['roc_auc']:.4f}"
            )

# Lưu kết quả từng seed
result_df = pd.DataFrame(results)
result_df.to_csv(
    OUTPUT_DIR / "noise_results_by_seed.csv",
    index=False
)

# Tổng hợp trung bình và độ lệch chuẩn
summary = result_df.groupby(
    ["window", "noise"]
).agg({
    "accuracy": ["mean", "std"],
    "f1_macro": ["mean", "std"],
    "roc_auc": ["mean", "std"]
})

summary.to_csv(OUTPUT_DIR / "noise_summary.csv")

print("\n========== TỔNG HỢP KẾT QUẢ NHIỄU ==========")
print(summary.round(4))

print("\nĐã lưu kết quả tại:", OUTPUT_DIR)