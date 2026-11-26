import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "robustness"
OUTPUT_DIR = DATA_DIR / "early_features"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = range(10)
WINDOWS = [2, 3, 5, 8, 12]


def extract_features(t, x, horizon):
    # Chỉ lấy dữ liệu đến thời điểm quan sát
    mask = t <= horizon
    tw = t[mask]
    xw = x[mask].astype(float)

    dt = np.diff(tw).mean()

    # Vận tốc và gia tốc trong cửa sổ quan sát
    velocity = np.gradient(xw, dt)
    acceleration = np.gradient(velocity, dt)

    # Lấy giá trị tại 5 vị trí trong cửa sổ
    sample_idx = np.linspace(
        0, len(xw) - 1, 5
    ).astype(int)

    features = {
        "x_start": xw[0],
        "x_end": xw[-1],
        "x_mean": np.mean(xw),
        "x_std": np.std(xw),
        "x_min": np.min(xw),
        "x_max": np.max(xw),
        "x_median": np.median(xw),

        "slope": (xw[-1] - xw[0]) / horizon,
        "auc": np.trapezoid(xw, tw),

        "v_mean": np.mean(velocity),
        "v_std": np.std(velocity),
        "v_max": np.max(velocity),
        "v_min": np.min(velocity),

        "acc_mean": np.mean(acceleration),
        "acc_std": np.std(acceleration),
    }

    for i, idx in enumerate(sample_idx):
        features[f"x_sample_{i}"] = xw[idx]

    return features


all_results = []

for seed in SEEDS:
    print(f"\nĐang xử lý seed {seed}...")

    trajectory_file = DATA_DIR / f"trajectories_seed_{seed}.npz"
    parameter_file = DATA_DIR / f"parameters_seed_{seed}.csv"

    data = np.load(trajectory_file)
    t = data["t"]
    x = data["x"]

    params = pd.read_csv(parameter_file)

    for horizon in WINDOWS:
        rows = []

        for i in range(len(x)):
            features = extract_features(t, x[i], horizon)

            features["nhan_2_lop"] = int(
                params.loc[i, "nhan_2_lop"]
            )
            features["seed"] = seed

            rows.append(features)

        df = pd.DataFrame(rows)
        df["seed"] = seed

        output_file = (
            OUTPUT_DIR /
            f"early_features_{horizon}y_seed_{seed}.csv"
        )
        df.to_csv(output_file, index=False)

        all_results.append(df.assign(window=horizon))

        print(
            f"  Cửa sổ {horizon} năm: "
            f"{len(df)} mẫu, {len(df.columns) - 3} đặc trưng"
        )

# Gộp toàn bộ kết quả
combined = pd.concat(all_results, ignore_index=True)

combined.to_csv(
    OUTPUT_DIR / "early_features_all.csv",
    index=False
)

print("\nHoàn thành trích xuất đặc trưng sớm.")
print("Tổng số dòng:", len(combined))
print("Các cửa sổ:", WINDOWS)
print("Thư mục lưu:", OUTPUT_DIR)