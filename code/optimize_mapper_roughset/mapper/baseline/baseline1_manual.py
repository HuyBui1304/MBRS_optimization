"""
Baseline 1 — Manual Mapper–MBRS
================================
Chọn tham số (N, p) thủ công từ lưới cố định, không tối ưu hóa.

Grid:
  N ∈ {10, 20, 30, 50, 80}
  p ∈ {0.2, 0.4, 0.6}
=> 15 cấu hình / dataset.

Mỗi cấu hình chạy 1 lần (seed cố định), tính γ_C, |C|, F, time.
Báo cáo toàn bộ grid + best manual.
"""

import os, sys, time
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn import datasets

# --- Thêm path kepler-mapper custom ---
KEPLER_PATH = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "kepler-mapper")
)
sys.path.insert(0, KEPLER_PATH)

import kmapper as km
from kmapper.CBRS import compute_apr_and_gamma

# ========== CẤU HÌNH ==========
SEED = 42
np.random.seed(SEED)

N_VALUES = [10, 20, 30, 50, 80]
P_VALUES = [0.2, 0.4, 0.6]

# Dataset configs: (name, X, y, n_clusters, alpha, bounds)
# alpha và n_clusters phải khớp với pipeline chính
DATASET_CONFIGS = {
    "iris":           {"n_clusters": 3, "alpha": 0.15},
    "wine":           {"n_clusters": 3, "alpha": 0.2},
    "breast_cancer":  {"n_clusters": 2, "alpha": 0.5},
    "lung_cancer":    {"n_clusters": 2, "alpha": 0.7},
    "heart":          {"n_clusters": 2, "alpha": 0.9},
    "cancer_patient": {"n_clusters": 3, "alpha": 0.8},
}


def load_all_datasets():
    """Load tất cả 6 datasets giống pipeline chính."""
    all_data = {}

    # Iris
    data = datasets.load_iris()
    X, y = data.data, data.target
    all_data["iris"] = (MinMaxScaler().fit_transform(X), y)

    # Wine
    data = datasets.load_wine()
    X, y = data.data, data.target
    all_data["wine"] = (MinMaxScaler().fit_transform(X), y)

    # Breast Cancer
    data = datasets.load_breast_cancer()
    X, y = data.data, data.target
    all_data["breast_cancer"] = (MinMaxScaler().fit_transform(X), y)

    # Lung Cancer
    dataset_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..", "..", "dataset")
    )
    lung_path = os.path.join(dataset_dir, "survey lung cancer.csv")
    if os.path.exists(lung_path):
        df = pd.read_csv(lung_path)
        le = LabelEncoder()
        for col in df.columns:
            if df[col].dtype == "object":
                df[col] = le.fit_transform(df[col])
        X = df.drop(columns=["LUNG_CANCER"]).values
        y = df["LUNG_CANCER"].values
        all_data["lung_cancer"] = (MinMaxScaler().fit_transform(X), y)
    else:
        print(f"[WARN] Lung cancer dataset not found at {lung_path}")

    # Heart
    heart_path = os.path.join(dataset_dir, "heart.csv")
    if os.path.exists(heart_path):
        df = pd.read_csv(heart_path)
        X = df.drop(columns=["target"]).values
        y = df["target"].values
        all_data["heart"] = (MinMaxScaler().fit_transform(X), y)
    else:
        print(f"[WARN] Heart dataset not found at {heart_path}")

    # Cancer Patient
    patient_path = os.path.join(dataset_dir, "cancer patient data sets.xlsx")
    if os.path.exists(patient_path):
        df = pd.read_excel(patient_path, engine="openpyxl")
        df["Patient Id"] = df["Patient Id"].astype(str).str.lstrip("P")
        X = df.drop(columns=["Level"]).values
        y = df["Level"].values
        all_data["cancer_patient"] = (MinMaxScaler().fit_transform(X), y)
    else:
        print(f"[WARN] Cancer patient dataset not found at {patient_path}")

    return all_data


def run_mapper_single(X_scaled, y, N, p, n_clusters):
    """
    Chạy Mapper 1 lần với tham số (N, p) cho trước.
    Trả về (gamma, K, time_elapsed) hoặc (None, None, time) nếu lỗi.
    """
    mapper = km.KeplerMapper(verbose=0)
    clusterer = KMeans(n_clusters=n_clusters, random_state=SEED)

    t0 = time.time()

    lens = mapper.fit_transform(X_scaled, projection=PCA(n_components=1))
    cover = km.Cover(n_cubes=N, perc_overlap=p)
    graph = mapper.map(lens, X_scaled, clusterer=clusterer, cover=cover)

    nodes = list(graph.get("nodes", {}).values())
    elapsed = time.time() - t0

    if not nodes:
        return None, 0, elapsed

    C = [set(idx) for idx in nodes if len(idx) > 0]
    if not C:
        return None, 0, elapsed

    gamma = compute_apr_and_gamma(C, y)
    K = len(C)

    return gamma, K, elapsed


def run_baseline1():
    """Chạy Baseline 1 cho tất cả datasets."""
    all_data = load_all_datasets()

    all_rows = []

    for ds_name, cfg in DATASET_CONFIGS.items():
        if ds_name not in all_data:
            print(f"[SKIP] {ds_name} not loaded")
            continue

        X_scaled, y = all_data[ds_name]
        n_clusters = cfg["n_clusters"]
        alpha = cfg["alpha"]
        n_samples = len(y)

        print(f"\n{'='*60}")
        print(f"Dataset: {ds_name} | shape={X_scaled.shape} | "
              f"classes={len(np.unique(y))} | alpha={alpha}")
        print(f"{'='*60}")

        best_F = -np.inf
        best_row = None

        for N in N_VALUES:
            for p in P_VALUES:
                gamma, K, elapsed = run_mapper_single(
                    X_scaled, y, N, p, n_clusters
                )

                if gamma is None:
                    F = -np.inf
                    print(f"  N={N:3d}, p={p:.1f} => EMPTY GRAPH")
                else:
                    K_tilde = K / n_samples
                    F = gamma - alpha * K_tilde
                    print(f"  N={N:3d}, p={p:.1f} => "
                          f"gamma={gamma:.4f}, K={K:3d}, "
                          f"F={F:.4f}, time={elapsed:.4f}s")

                row = {
                    "dataset": ds_name,
                    "N": N,
                    "p": p,
                    "gamma_C": gamma,
                    "K": K,
                    "n_samples": n_samples,
                    "alpha": alpha,
                    "F": F if F != -np.inf else None,
                    "time_sec": elapsed,
                }
                all_rows.append(row)

                if F > best_F:
                    best_F = F
                    best_row = row

        if best_row is not None:
            print(f"\n  >>> Best manual: N={best_row['N']}, p={best_row['p']}, "
                  f"F={best_row['F']:.4f}, gamma_C={best_row['gamma_C']:.4f}, "
                  f"K={best_row['K']}")

    # Lưu kết quả
    df = pd.DataFrame(all_rows)
    out_dir = os.path.dirname(os.path.abspath(__file__))

    # Bảng đầy đủ (toàn bộ grid)
    full_path = os.path.join(out_dir, "baseline1_full_grid.csv")
    df.to_csv(full_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved full grid: {full_path}")

    # Bảng best per dataset
    best_rows = []
    for ds_name in DATASET_CONFIGS:
        ds_df = df[df["dataset"] == ds_name].dropna(subset=["F"])
        if len(ds_df) > 0:
            best_idx = ds_df["F"].idxmax()
            best_rows.append(ds_df.loc[best_idx])
    if best_rows:
        df_best = pd.DataFrame(best_rows)
        best_path = os.path.join(out_dir, "baseline1_best_per_dataset.csv")
        df_best.to_csv(best_path, index=False, encoding="utf-8-sig")
        print(f"Saved best per dataset: {best_path}")

    return df


if __name__ == "__main__":
    df = run_baseline1()
    print("\n\nDone!")
