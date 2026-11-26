
import pathlib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    adjusted_rand_score,
    silhouette_score
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "robustness"

SEEDS = range(10)
N_TREES = 200

FEATURE_EXCLUDE = [
    "R_peak",
    "nhan_2_lop",
    "nhan_3_lop",
    "seed"
]


# ==========================================
# 2. RANDOM FOREST
# ==========================================

def evaluate_rf(df, seed):

    features = [
        c for c in df.columns
        if c not in FEATURE_EXCLUDE
    ]

    X = df[features].replace(
        [np.inf, -np.inf], np.nan
    )

    # Không thay đổi dữ liệu gốc
    if X.isna().any().any():
        raise ValueError("Đặc trưng chứa NaN hoặc Inf")

    y = df["nhan_2_lop"]

    model = RandomForestClassifier(
        n_estimators=N_TREES,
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

    result = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=1
    )

    return {
        "seed": seed,
        "accuracy": result["test_accuracy"].mean(),
        "accuracy_std": result["test_accuracy"].std(),
        "bal_acc": result["test_balanced_accuracy"].mean(),
        "f1_macro": result["test_f1_macro"].mean(),
        "roc_auc": result["test_roc_auc"].mean()
    }


# ==========================================
# 3. K-MEANS
# ==========================================

def evaluate_kmeans(df, seed):

    features = [
        c for c in df.columns
        if c not in FEATURE_EXCLUDE
    ]

    X = df[features].to_numpy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    y_true = df["nhan_2_lop"].to_numpy()

    results = []

    # Lấy mẫu cố định để tính Silhouette
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(
        len(X_scaled),
        size=min(5000, len(X_scaled)),
        replace=False
    )

    for k in [2, 3, 4]:

        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=seed
        )

        labels = model.fit_predict(X_scaled)

        ari = adjusted_rand_score(
            y_true,
            labels
        )

        silhouette = silhouette_score(
            X_scaled[sample_idx],
            labels[sample_idx]
        )

        results.append({
            "seed": seed,
            "K": k,
            "ARI": ari,
            "Silhouette": silhouette,
            "inertia": model.inertia_
        })

    return results


# ==========================================
# 4. MAIN
# ==========================================

def main():

    rf_results = []
    km_results = []

    for seed in SEEDS:

        print(f"\nĐang đánh giá seed {seed}...")

        path = DATA_DIR / f"features_seed_{seed}.csv"
        df = pd.read_csv(path)

        rf = evaluate_rf(df, seed)
        rf_results.append(rf)

        print("Random Forest:", rf)

        km = evaluate_kmeans(df, seed)
        km_results.extend(km)

        print("K-means:", km)

    # Lưu kết quả từng seed
    rf_df = pd.DataFrame(rf_results)
    km_df = pd.DataFrame(km_results)

    rf_df.to_csv(
        DATA_DIR / "rf_results_by_seed.csv",
        index=False
    )

    km_df.to_csv(
        DATA_DIR / "kmeans_results_by_seed.csv",
        index=False
    )

    # Tổng hợp trung bình và độ lệch chuẩn
    rf_summary = rf_df.drop(
        columns=["seed"]
    ).agg(["mean", "std"]).T

    km_summary = km_df.groupby("K")[
        ["ARI", "Silhouette", "inertia"]
    ].agg(["mean", "std"])

    rf_summary.to_csv(
        DATA_DIR / "rf_summary.csv"
    )

    km_summary.to_csv(
        DATA_DIR / "kmeans_summary.csv"
    )

    print("\n==============================")
    print("KẾT QUẢ RANDOM FOREST")
    print("==============================")
    print(rf_summary.round(4))

    print("\n==============================")
    print("KẾT QUẢ K-MEANS")
    print("==============================")
    print(km_summary.round(4))

    print("\nĐã lưu toàn bộ kết quả tại:", DATA_DIR)


if __name__ == "__main__":
    main()
