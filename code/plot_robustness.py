import pathlib
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "robustness"
FIG_DIR = ROOT / "figures" / "robustness"
FIG_DIR.mkdir(parents=True, exist_ok=True)

rf = pd.read_csv(DATA_DIR / "rf_results_by_seed.csv")
km = pd.read_csv(DATA_DIR / "kmeans_results_by_seed.csv")

# 1. Random Forest: độ ổn định qua 10 seed
metrics = ["accuracy", "bal_acc", "f1_macro", "roc_auc"]

plt.figure(figsize=(9, 5))
for metric in metrics:
    plt.plot(rf["seed"], rf[metric], marker="o", label=metric)

plt.xlabel("Random seed")
plt.ylabel("Score")
plt.title("Random Forest performance across 10 seeds")
plt.xticks(range(10))
plt.ylim(0.9, 1.01)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "rf_stability.png", dpi=300)
plt.close()

# 2. K-means: ARI theo số cụm
plt.figure(figsize=(8, 5))

for k in sorted(km["K"].unique()):
    subset = km[km["K"] == k]
    plt.plot(subset["seed"], subset["ARI"],
             marker="o", label=f"K={k}")

plt.xlabel("Random seed")
plt.ylabel("Adjusted Rand Index")
plt.title("K-means ARI across 10 seeds")
plt.xticks(range(10))
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "kmeans_ari.png", dpi=300)
plt.close()

# 3. So sánh ARI và Silhouette
summary = km.groupby("K").agg({
    "ARI": ["mean", "std"],
    "Silhouette": ["mean", "std"]
})

x = np.arange(len(summary))
width = 0.35

plt.figure(figsize=(8, 5))
plt.bar(x - width/2, summary["ARI"]["mean"],
        width, label="ARI")
plt.bar(x + width/2, summary["Silhouette"]["mean"],
        width, label="Silhouette")

plt.xticks(x, [f"K={k}" for k in summary.index])
plt.ylabel("Score")
plt.title("K-means clustering performance")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "kmeans_comparison.png", dpi=300)
plt.close()

# 4. Phân bố kết quả Random Forest
plt.figure(figsize=(8, 5))
plt.boxplot(
    [rf[m].values for m in metrics],
    tick_labels=metrics
)
plt.ylabel("Score")
plt.title("Random Forest score distribution")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "rf_distribution.png", dpi=300)
plt.close()

print("Đã tạo 4 biểu đồ tại:", FIG_DIR)