import pathlib
import pandas as pd
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASE = ROOT / "data" / "robustness"

OUT = ROOT / "figures" / "robustness"
OUT.mkdir(parents=True, exist_ok=True)

# Đọc kết quả
early = pd.read_csv(
    BASE / "early_results" / "early_rf_results_by_seed.csv"
)

noise = pd.read_csv(
    BASE / "noise_results" / "noise_results_by_seed.csv"
)

# 1. Hiệu suất theo cửa sổ quan sát
summary = early.groupby("window").mean(numeric_only=True)

plt.figure(figsize=(8, 5))

for metric in ["accuracy", "f1_macro", "roc_auc"]:
    plt.plot(
        summary.index,
        summary[metric],
        marker="o",
        label=metric
    )

plt.xlabel("Observation window (years)")
plt.ylabel("Score")
plt.title("Early prediction performance")
plt.xticks([2, 3, 5, 8, 12])
plt.ylim(0.85, 1.01)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "early_performance.png", dpi=300)
plt.close()

# 2. Accuracy theo mức nhiễu
noise_summary = noise.groupby(
    ["window", "noise"]
)["accuracy"].mean().reset_index()

plt.figure(figsize=(8, 5))

for window in sorted(noise_summary["window"].unique()):
    subset = noise_summary[
        noise_summary["window"] == window
    ]

    plt.plot(
        subset["noise"] * 100,
        subset["accuracy"],
        marker="o",
        label=f"{window} years"
    )

plt.xlabel("Noise level (%)")
plt.ylabel("Accuracy")
plt.title("Random Forest robustness to noise")
plt.xticks([0, 1, 5, 10, 20])
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "noise_robustness.png", dpi=300)
plt.close()

# 3. F1 theo mức nhiễu
f1_summary = noise.groupby(
    ["window", "noise"]
)["f1_macro"].mean().reset_index()

plt.figure(figsize=(8, 5))

for window in sorted(f1_summary["window"].unique()):
    subset = f1_summary[
        f1_summary["window"] == window
    ]

    plt.plot(
        subset["noise"] * 100,
        subset["f1_macro"],
        marker="o",
        label=f"{window} years"
    )

plt.xlabel("Noise level (%)")
plt.ylabel("F1-macro")
plt.title("F1-macro under different noise levels")
plt.xticks([0, 1, 5, 10, 20])
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "noise_f1.png", dpi=300)
plt.close()

print("Đã tạo 3 biểu đồ tại:", OUT)