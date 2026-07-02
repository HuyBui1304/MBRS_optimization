"""
Baseline 2 — Carrière et al. (2018) Rule-of-Thumb
===================================================
Suy ra tham số Mapper từ dữ liệu và độ biến thiên của filter,
không tối ưu hóa hàm mục tiêu.

4 bước:
  1. Fix gain g = 0.4  =>  p = g
  2. Ước lượng δ_n bằng subsampling Hausdorff
  3. Tính V_n(δ_n) = biến thiên cục bộ của filter ở thang δ
  4. Suy ra r_n = V_n(δ_n) / g  =>  N từ r_n

Kết quả: 1 cấu hình (N, p) duy nhất / dataset.
"""

import os, sys, time
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.neighbors import BallTree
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

GAIN = 0.4          # g ∈ (1/3, 1/2), chuẩn nhất
BETA = 0.001        # β > 0 nhỏ cho subsampling
K_SUBSAMPLE = 50    # số lần lặp lấy mẫu con

# Khớp với pipeline chính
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


# =====================================================
# Bước 2: Ước lượng δ_n bằng subsampling Hausdorff
# =====================================================
def estimate_delta_n(X, beta=BETA, K=K_SUBSAMPLE, seed=SEED):
    """
    Ước lượng δ_n theo Carrière et al. (2018), Eq. (9).

    s_n = n / (log(n))^{1+β}
    Lặp K lần:
      - Lấy mẫu con kích thước s_n
      - Tính d_H(subset, X) = max_{x ∈ X} min_{z ∈ subset} ||x - z||
    Trả về trung bình các d_H.
    """
    rng = np.random.RandomState(seed)
    n = X.shape[0]
    s_n = int(n / (np.log(n) ** (1 + beta)))
    s_n = max(s_n, 2)  # tối thiểu 2 điểm

    hausdorff_values = []

    for _ in range(K):
        # Lấy mẫu con ngẫu nhiên
        indices = rng.choice(n, size=s_n, replace=False)
        X_sub = X[indices]

        # Tính d_H(X_sub, X) = max_{x ∈ X} min_{z ∈ X_sub} ||x - z||
        # Dùng BallTree để tăng tốc
        tree = BallTree(X_sub)
        dists, _ = tree.query(X, k=1)  # khoảng cách min từ mỗi x ∈ X đến X_sub
        d_H = dists.max()
        hausdorff_values.append(d_H)

    delta_n = np.mean(hausdorff_values)
    return delta_n, s_n


# =====================================================
# Bước 3: Tính V_n(δ_n)
# =====================================================
def compute_Vn(X, lens, delta_n):
    """
    V_n(δ_n) = max{ |f(x) - f(x')| : ||x - x'|| ≤ δ_n }

    Với mỗi điểm x_i, tìm các điểm x_j trong bán kính δ_n,
    rồi lấy max |f_i - f_j| trên tất cả các cặp.
    """
    tree = BallTree(X)
    # Tìm tất cả neighbors trong bán kính δ_n
    neighbors_list = tree.query_radius(X, r=delta_n)

    lens_flat = lens.ravel()
    V_n = 0.0

    for i, neighbors in enumerate(neighbors_list):
        if len(neighbors) <= 1:
            continue
        f_i = lens_flat[i]
        f_neighbors = lens_flat[neighbors]
        max_diff = np.max(np.abs(f_neighbors - f_i))
        if max_diff > V_n:
            V_n = max_diff

    return V_n


# =====================================================
# Bước 4: Suy ra N từ r_n
# =====================================================
def compute_N_from_rule(lens, V_n, g=GAIN):
    """
    r_n = V_n(δ_n) / g
    L = max(f) - min(f)
    N = ceil((L/r - g) / (1 - g))
    """
    r_n = V_n / g
    L = lens.max() - lens.min()

    if r_n <= 0 or L <= 0:
        return 10, r_n  # fallback

    ratio = L / r_n
    N_raw = (ratio - g) / (1 - g)
    N = max(int(np.ceil(N_raw)), 2)  # tối thiểu 2

    return N, r_n


# =====================================================
# Pipeline chính
# =====================================================
def run_carriere_baseline(X_scaled, y, n_clusters, alpha, dataset_name):
    """
    Chạy toàn bộ pipeline Carrière cho 1 dataset.
    Trả về dict kết quả.
    """
    g = GAIN
    p = g  # overlap = gain

    mapper = km.KeplerMapper(verbose=0)
    clusterer = KMeans(n_clusters=n_clusters, random_state=SEED)

    t0 = time.time()

    # Bước 1: Tạo lens (giống pipeline chính)
    lens = mapper.fit_transform(X_scaled, projection=PCA(n_components=1))

    # Bước 2: Ước lượng δ_n
    delta_n, s_n = estimate_delta_n(X_scaled)

    # Bước 3: Tính V_n(δ_n)
    V_n = compute_Vn(X_scaled, lens, delta_n)

    # Bước 4: Suy ra N
    N, r_n = compute_N_from_rule(lens, V_n, g)

    # Chạy Mapper với (N, p) suy ra
    cover = km.Cover(n_cubes=N, perc_overlap=p)
    graph = mapper.map(lens, X_scaled, clusterer=clusterer, cover=cover)

    elapsed = time.time() - t0

    # Tính các chỉ số
    nodes = list(graph.get("nodes", {}).values())
    n_samples = len(y)

    if not nodes:
        return {
            "dataset": dataset_name, "N": N, "p": p, "g": g,
            "delta_n": delta_n, "s_n": s_n, "V_n": V_n, "r_n": r_n,
            "gamma_C": None, "K": 0, "F": None,
            "n_samples": n_samples, "alpha": alpha, "time_sec": elapsed,
            "error": "Empty graph",
        }

    C = [set(idx) for idx in nodes if len(idx) > 0]
    if not C:
        return {
            "dataset": dataset_name, "N": N, "p": p, "g": g,
            "delta_n": delta_n, "s_n": s_n, "V_n": V_n, "r_n": r_n,
            "gamma_C": None, "K": 0, "F": None,
            "n_samples": n_samples, "alpha": alpha, "time_sec": elapsed,
            "error": "Empty covering",
        }

    gamma = compute_apr_and_gamma(C, y)
    K = len(C)
    K_tilde = K / n_samples
    F = gamma - alpha * K_tilde

    return {
        "dataset": dataset_name,
        "N": N,
        "p": round(p, 4),
        "g": g,
        "delta_n": round(delta_n, 6),
        "s_n": s_n,
        "V_n": round(V_n, 6),
        "r_n": round(r_n, 6),
        "gamma_C": round(gamma, 4),
        "K": K,
        "n_samples": n_samples,
        "alpha": alpha,
        "F": round(F, 4),
        "time_sec": round(elapsed, 4),
        "error": None,
    }


def run_baseline2():
    """Chạy Baseline 2 cho tất cả datasets."""
    all_data = load_all_datasets()
    all_rows = []

    for ds_name, cfg in DATASET_CONFIGS.items():
        if ds_name not in all_data:
            print(f"[SKIP] {ds_name} not loaded")
            continue

        X_scaled, y = all_data[ds_name]
        n_clusters = cfg["n_clusters"]
        alpha = cfg["alpha"]

        print(f"\n{'='*60}")
        print(f"Dataset: {ds_name} | shape={X_scaled.shape} | "
              f"classes={len(np.unique(y))} | alpha={alpha}")
        print(f"{'='*60}")

        result = run_carriere_baseline(
            X_scaled, y, n_clusters, alpha, ds_name
        )

        print(f"  g (gain)     = {result['g']}")
        print(f"  s_n (subset) = {result['s_n']}")
        print(f"  delta_n      = {result['delta_n']}")
        print(f"  V_n(delta_n) = {result['V_n']}")
        print(f"  r_n          = {result['r_n']}")
        print(f"  => N = {result['N']}, p = {result['p']}")
        print()

        if result["error"]:
            print(f"  ERROR: {result['error']}")
        else:
            print(f"  gamma_C = {result['gamma_C']}")
            print(f"  K       = {result['K']}")
            print(f"  F       = {result['F']}")
            print(f"  time    = {result['time_sec']}s")

        all_rows.append(result)

    # Lưu kết quả
    df = pd.DataFrame(all_rows)
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "baseline2_carriere.csv")
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved results: {out_path}")

    return df


if __name__ == "__main__":
    df = run_baseline2()
    print("\n\nDone!")
