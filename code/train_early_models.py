import pathlib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "robustness" / "early_features"
OUTPUT_DIR = ROOT / "data" / "robustness" / "early_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = range(10)
WINDOWS = [2, 3, 5, 8, 12]

FEATURE_EXCLUDE = ["nhan_2_lop", "seed"]

results = []

for window in WINDOWS:
    print(f"\n{'=' * 45}")
    print(f"ĐÁNH GIÁ CỬA SỔ {window} NĂM")
    print("=" * 45)

    for seed in SEEDS:
        file = DATA_DIR / f"early_features_{window}y_seed_{seed}.csv"
        df = pd.read_csv(file)

        features = [
            c for c in df.columns
            if c not in FEATURE_EXCLUDE
        ]

        X = df[features]
        y = df["nhan_2_lop"]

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
            "balanced_accuracy": "balanced_accuracy",
            "f1_macro": "f1_macro",
            "roc_auc": "roc_auc"
        }

        scores = cross_validate(
            model,
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=1
        )

        result = {
            "window": window,
            "seed": seed,
            "n_features": len(features),
            "accuracy": scores["test_accuracy"].mean(),
            "bal_acc": scores["test_balanced_accuracy"].mean(),
            "f1_macro": scores["test_f1_macro"].mean(),
            "roc_auc": scores["test_roc_auc"].mean()
        }

        results.append(result)

        print(
            f"Seed {seed}: "
            f"Accuracy={result['accuracy']:.4f}, "
            f"F1={result['f1_macro']:.4f}, "
            f"AUC={result['roc_auc']:.4f}"
        )

# Lưu kết quả từng seed
results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "early_rf_results_by_seed.csv",
    index=False
)

# Tổng hợp trung bình và độ lệch chuẩn
summary = results_df.groupby("window").agg({
    "accuracy": ["mean", "std"],
    "bal_acc": ["mean", "std"],
    "f1_macro": ["mean", "std"],
    "roc_auc": ["mean", "std"]
})

summary.to_csv(OUTPUT_DIR / "early_rf_summary.csv")

print("\n========== KẾT QUẢ TỔNG HỢP ==========")
print(summary.round(4))

print("\nĐã lưu kết quả tại:", OUTPUT_DIR)