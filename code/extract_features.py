
import pathlib
import numpy as np
import pandas as pd

# ==========================================
# 1. CẤU HÌNH
# ==========================================

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "robustness"

N_SEEDS = 10
DT = 0.01
T = 60.0


# ==========================================
# 2. HÀM TRÍCH XUẤT ĐẶC TRƯNG
# ==========================================

def extract_features(x, t):

    n = x.shape[0]
    F = pd.DataFrame(index=range(n))

    # Đạo hàm bậc 1 và bậc 2
    v = np.gradient(x, DT, axis=1)
    acc = np.gradient(v, DT, axis=1)

    # 1. Giá trị quỹ đạo tại 9 thời điểm
    for year in [1, 2, 3, 5, 8, 12, 20, 40, 60]:
        idx = int(round(year / DT))
        F[f"x_{year}"] = x[:, idx]

    # 2. Tốc độ tăng trưởng tại 6 khoảng
    windows = [
        (0, 2), (2, 5), (5, 8),
        (8, 12), (12, 20), (20, 40)
    ]

    for start, end in windows:
        i1 = int(round(start / DT))
        i2 = int(round(end / DT))

        F[f"slope_{start}_{end}"] = (
            x[:, i2] - x[:, i1]
        ) / (end - start)

    # 3. Thống kê vận tốc
    F["v_mean"] = np.mean(v, axis=1)
    F["v_std"] = np.std(v, axis=1)
    F["v_max"] = np.max(v, axis=1)
    F["v_min"] = np.min(v, axis=1)
    F["v_q90"] = np.quantile(v, 0.90, axis=1)
    F["v_q10"] = np.quantile(v, 0.10, axis=1)

    # 4. Đặc trưng tổng hợp
    F["AUC"] = np.trapezoid(x, dx=DT, axis=1)
    F["x_max"] = np.max(x, axis=1)
    F["x_final"] = x[:, -1]

    # 5. Thời điểm vượt ngưỡng
    for threshold, name in [
        (0.25, "T25"),
        (0.50, "T50"),
        (0.80, "T80")
    ]:
        crossed = x >= threshold
        idx = crossed.argmax(axis=1)

        F[name] = np.where(
            crossed.any(axis=1),
            t[idx],
            T
        )

    # 6. Thống kê gia tốc
    F["acc_mean"] = np.mean(acc, axis=1)
    F["acc_std"] = np.std(acc, axis=1)

    return F


# ==========================================
# 3. XỬ LÝ 10 SEED
# ==========================================

def main():

    all_features = []

    for seed in range(N_SEEDS):

        print(f"\nĐang xử lý seed {seed}...")

        trajectory_file = (
            DATA_DIR / f"trajectories_seed_{seed}.npz"
        )

        parameter_file = (
            DATA_DIR / f"parameters_seed_{seed}.csv"
        )

        # Đọc dữ liệu
        data = np.load(trajectory_file)

        t = data["t"]
        x = data["x"]

        params = pd.read_csv(parameter_file)

        # Trích xuất đặc trưng
        F = extract_features(x, t)

        # Gắn nhãn
        F["R_peak"] = params["R_peak"].values
        F["nhan_2_lop"] = (
            params["nhan_2_lop"].values
        )
        F["nhan_3_lop"] = (
            params["nhan_3_lop"].values
        )

        # Gắn seed
        F["seed"] = seed

        # Lưu từng seed
        output = (
            DATA_DIR / f"features_seed_{seed}.csv"
        )

        F.to_csv(output, index=False)

        all_features.append(F)

        print("Số mẫu:", len(F))
        print("Số đặc trưng:", 29)

    # ======================================
    # 4. GỘP 40.000 MẪU
    # ======================================

    combined = pd.concat(
        all_features,
        ignore_index=True
    )

    combined.to_csv(
        DATA_DIR / "features_all.csv",
        index=False
    )

    # ======================================
    # 5. KIỂM TRA
    # ======================================

    feature_columns = [
        c for c in combined.columns
        if c not in [
            "R_peak", "nhan_2_lop",
            "nhan_3_lop", "seed"
        ]
    ]

    print("\n==============================")
    print("HOÀN THÀNH TRÍCH XUẤT")
    print("==============================")

    print("Tổng số mẫu:", len(combined))
    print("Số đặc trưng:", len(feature_columns))

    print("\nKiểm tra giá trị thiếu:")
    print(combined[feature_columns].isna().sum())

    print("\nThống kê đặc trưng:")
    print(combined[feature_columns].describe().round(4))

    print("\nĐã lưu:", DATA_DIR / "features_all.csv")


if __name__ == "__main__":
    main()
