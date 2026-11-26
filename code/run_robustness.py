
"""
GIAI ĐOẠN 1: SINH 4.000 QUỸ ĐẠO VỚI NHIỀU RANDOM SEED

Sử dụng hàm make_dataset() từ rsi_dataset.py gốc.
Mỗi seed sinh một bộ dữ liệu độc lập.
"""

import argparse
import json
import pathlib

import numpy as np
import pandas as pd

from rsi_dataset import make_dataset


# =====================================================
# 1. CẤU HÌNH
# =====================================================

ROOT = pathlib.Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "robustness"
DATA_DIR.mkdir(parents=True, exist_ok=True)

TONG_SEED = 10
SO_QUY_DAO = 4000

# Tham số mô phỏng lấy từ code gốc
T = 60.0
DT = 0.01


# =====================================================
# 2. HÀM SINH DỮ LIỆU CHO MỘT SEED
# =====================================================

def generate_one_seed(seed, n):

    print(f"\nĐang sinh dữ liệu seed {seed}...")

    # Sử dụng hàm gốc
    t, x, df = make_dataset(N=n, seed=seed)

    # Chuyển quỹ đạo sang float32 để tiết kiệm bộ nhớ
    x = x.astype(np.float32)

    # Xác định nhãn 2 lớp
    y2 = (df["R_peak"] > 1).astype(int)

    # Xác định nhãn 3 lớp
    y3 = np.digitize(df["R_peak"].values, [1.0, 2.0])

    # Lưu quỹ đạo và tham số
    trajectory_file = DATA_DIR / f"trajectories_seed_{seed}.npz"

    np.savez_compressed(
        trajectory_file,
        t=t,
        x=x
    )

    # Lưu thông tin tham số và nhãn
    result = df.copy()
    result["nhan_2_lop"] = y2
    result["nhan_3_lop"] = y3
    result["seed"] = seed

    parameter_file = DATA_DIR / f"parameters_seed_{seed}.csv"

    result.to_csv(parameter_file, index=False)

    # Thống kê
    summary = {
        "seed": int(seed),
        "n_quy_dao": int(n),
        "n_diem_moi_quy_dao": int(x.shape[1]),
        "tong_so_diem": int(x.size),
        "thoi_gian_mo_phong": T,
        "buoc_thoi_gian": DT,
        "so_lop_2": {
            "can_toi_han": int((y2 == 0).sum()),
            "sieu_toi_han": int((y2 == 1).sum())
        },
        "so_lop_3": {
            "can_toi_han": int((y3 == 0).sum()),
            "sieu_toi_han_yeu": int((y3 == 1).sum()),
            "sieu_toi_han_manh": int((y3 == 2).sum())
        },
        "R_peak_mean": float(df["R_peak"].mean()),
        "R_peak_std": float(df["R_peak"].std())
    }

    print(f"Hoàn thành seed {seed}")
    print(f"Số quỹ đạo: {n}")
    print(f"Số điểm/quỹ đạo: {x.shape[1]}")
    print(f"Tỷ lệ 2 lớp: {np.bincount(y2) / n}")

    return summary


# =====================================================
# 3. CHẠY NHIỀU SEED
# =====================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seeds",
        type=int,
        default=TONG_SEED
    )

    parser.add_argument(
        "--n",
        type=int,
        default=SO_QUY_DAO
    )

    args = parser.parse_args()

    summaries = []

    for seed in range(args.seeds):

        summary = generate_one_seed(seed, args.n)

        summaries.append(summary)

    # Lưu thống kê tất cả seed
    summary_file = DATA_DIR / "generation_summary.json"

    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(
            summaries,
            f,
            ensure_ascii=False,
            indent=4
        )

    # Tạo bảng tổng hợp
    summary_df = pd.DataFrame([
        {
            "seed": s["seed"],
            "so_quy_dao": s["n_quy_dao"],
            "so_diem": s["n_diem_moi_quy_dao"],
            "can_toi_han": s["so_lop_2"]["can_toi_han"],
            "sieu_toi_han": s["so_lop_2"]["sieu_toi_han"],
            "R_peak_mean": s["R_peak_mean"],
            "R_peak_std": s["R_peak_std"]
        }
        for s in summaries
    ])

    summary_df.to_csv(
        DATA_DIR / "generation_summary.csv",
        index=False
    )

    print("\n====================================")
    print("HOÀN THÀNH SINH QUỸ ĐẠO")
    print("====================================")

    print(f"Tổng số seed: {args.seeds}")
    print(f"Tổng số quỹ đạo: {args.seeds * args.n:,}")

    print("\nBảng tổng hợp:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
