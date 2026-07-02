"""
Chạy cả 2 baseline và tổng hợp kết quả so sánh.
"""

import os
import pandas as pd
from baseline1_manual import run_baseline1
from baseline2_carriere import run_baseline2

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def summarize():
    """Tổng hợp best-of-grid (Baseline 1) và Carrière (Baseline 2)."""

    # --- Baseline 1: lấy best F per dataset ---
    b1_path = os.path.join(OUT_DIR, "baseline1_full_grid.csv")
    df_b1 = pd.read_csv(b1_path)

    b1_best = []
    for ds in df_b1["dataset"].unique():
        ds_df = df_b1[df_b1["dataset"] == ds].dropna(subset=["F"])
        if len(ds_df) == 0:
            continue
        best = ds_df.loc[ds_df["F"].idxmax()]
        b1_best.append({
            "dataset": ds,
            "method": "Manual (best in grid)",
            "N": int(best["N"]),
            "p": best["p"],
            "gamma_C": best["gamma_C"],
            "K": int(best["K"]),
            "F": best["F"],
            "time_sec": best["time_sec"],
        })

    # --- Baseline 2 ---
    b2_path = os.path.join(OUT_DIR, "baseline2_carriere.csv")
    df_b2 = pd.read_csv(b2_path)

    b2_rows = []
    for _, row in df_b2.iterrows():
        b2_rows.append({
            "dataset": row["dataset"],
            "method": "Carrière (2018)",
            "N": int(row["N"]),
            "p": row["p"],
            "gamma_C": row["gamma_C"],
            "K": int(row["K"]),
            "F": row["F"],
            "time_sec": row["time_sec"],
        })

    # --- Gộp ---
    df_summary = pd.DataFrame(b1_best + b2_rows)
    df_summary = df_summary.sort_values(["dataset", "method"])

    out_path = os.path.join(OUT_DIR, "baselines_summary.csv")
    df_summary.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 70)
    print("BASELINES SUMMARY")
    print("=" * 70)
    print(df_summary.to_string(index=False))
    print(f"\nSaved: {out_path}")

    return df_summary


if __name__ == "__main__":
    print("=" * 70)
    print("BASELINE 1 — Manual Grid")
    print("=" * 70)
    run_baseline1()

    print("\n\n")
    print("=" * 70)
    print("BASELINE 2 — Carrière et al. (2018)")
    print("=" * 70)
    run_baseline2()

    print("\n\n")
    summarize()
    print("\nAll baselines done!")
