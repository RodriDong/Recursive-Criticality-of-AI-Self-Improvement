from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# Project paths
ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = (
    ROOT / "data" / "robustness" /
    "clean_noisy_results" / "clean_noisy_results_by_seed.csv"
)
OUTPUT_DIR = ROOT / "figures" / "robustness"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load results from the Clean Train - Noisy Test experiment
df = pd.read_csv(INPUT_FILE)

required = {"window", "noise_level", "accuracy", "f1_macro"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Missing columns in input CSV: {sorted(missing)}")

summary = (
    df.groupby(["window", "noise_level"])[["accuracy", "f1_macro"]]
    .agg(["mean", "std"])
    .reset_index()
)

# Flatten multi-index column names
summary.columns = [
    "_".join(str(part) for part in col if str(part) != "")
    if isinstance(col, tuple) else col
    for col in summary.columns
]

# Plot 1: Accuracy
plt.figure(figsize=(9, 6))
for window in sorted(summary["window"].unique()):
    part = summary[summary["window"] == window].sort_values("noise_level")
    plt.plot(
        part["noise_level"],
        part["accuracy_mean"],
        marker="o",
        linewidth=2,
        label=f"{window} years",
    )
    plt.fill_between(
        part["noise_level"],
        part["accuracy_mean"] - part["accuracy_std"],
        part["accuracy_mean"] + part["accuracy_std"],
        alpha=0.12,
    )

plt.xlabel("Input noise level (%)")
plt.ylabel("Accuracy")
plt.title("Clean Train - Noisy Test: Accuracy")
plt.xticks([0, 1, 5, 10, 20])
plt.ylim(0, 1.02)
plt.grid(True, alpha=0.3)
plt.legend(title="Observation window")
plt.tight_layout()
accuracy_path = OUTPUT_DIR / "clean_noisy_accuracy.png"
plt.savefig(accuracy_path, dpi=300, bbox_inches="tight")
plt.close()

# Plot 2: Macro F1
plt.figure(figsize=(9, 6))
for window in sorted(summary["window"].unique()):
    part = summary[summary["window"] == window].sort_values("noise_level")
    plt.plot(
        part["noise_level"],
        part["f1_macro_mean"],
        marker="o",
        linewidth=2,
        label=f"{window} years",
    )
    plt.fill_between(
        part["noise_level"],
        part["f1_macro_mean"] - part["f1_macro_std"],
        part["f1_macro_mean"] + part["f1_macro_std"],
        alpha=0.12,
    )

plt.xlabel("Input noise level (%)")
plt.ylabel("Macro F1-score")
plt.title("Clean Train - Noisy Test: Macro F1")
plt.xticks([0, 1, 5, 10, 20])
plt.ylim(0, 1.02)
plt.grid(True, alpha=0.3)
plt.legend(title="Observation window")
plt.tight_layout()
f1_path = OUTPUT_DIR / "clean_noisy_f1.png"
plt.savefig(f1_path, dpi=300, bbox_inches="tight")
plt.close()

print("Da tao 2 bieu do:")
print(accuracy_path)
print(f1_path)
print("Hoan tat!")
