# optimization.py
from __future__ import annotations

import time
import importlib
from functools import lru_cache
from typing import Dict, List, Tuple, Union

import numpy as np
import kmapper as km
from kmapper.CBRS import compute_apr_and_gamma
from sklearn.preprocessing import MinMaxScaler
from sklearn.base import BaseEstimator
from mealpy import FloatVar


def optimization(
    X: np.ndarray,
    y: np.ndarray,
    lens: np.ndarray,
    clusterer: BaseEstimator,
    bounds: Tuple[Tuple[float, float], Tuple[float, float]],
    result_file: str,
    *,
    algorithms: List[str] = ("GWO", "PSO"),
    epoch: int = 20,
    pop_size: int = 20,
    overlap_round: int = 4,            
    file_mode: str = "w",               
    verbose: bool = False,
    # ===== NEW: penalty hyperparams =====
    alpha: float = 0.2,                 # hệ số phạt độ phức tạp (0.1~0.5 thường ổn)
    kmax: Union[int, None] = None,      # ràng buộc cứng số cụm; None = không dùng
    seed: Union[int, None] = None,      # random seed để tái lập kết quả
) -> Dict[str, Dict[str, Union[float, int]]]:
    if seed is not None:
        np.random.seed(seed)

    X_scaled = MinMaxScaler().fit_transform(X)
    n_samples = int(X_scaled.shape[0])

    mapper = km.KeplerMapper(verbose=0)

    # ===== CHANGED: trả về (gamma, K) =====
    @lru_cache(maxsize=None)
    def _metrics_cached(N_int: int, a_quant: float) -> Tuple[float, int]:
        cover = km.Cover(n_cubes=int(N_int), perc_overlap=float(a_quant))
        graph = mapper.map(lens, X_scaled, clusterer=clusterer, cover=cover)

        # ---- added: guard graph rỗng / node rỗng để tránh lỗi downstream ----
        nodes = list(graph.get("nodes", {}).values())
        if not nodes:
            return 0.0, 0
        C = [set(idx) for idx in nodes if len(idx) > 0]
        if not C:
            return 0.0, 0

        lam = compute_apr_and_gamma(C, y)   # gamma (Y)
        K = len(C)                           # số cụm = độ phức tạp
        return lam, K

    # ===== CHANGED: mục tiêu có phạt =====
    def objective_function(Xv: List[float]) -> float:
        try:
            N = int(round(float(Xv[0])))
            a = float(Xv[1])
        except Exception:
            return 1e9

        if N <= 1 or not (0.0 < a < 1.0):
            return 1e9

        a_q = round(a, overlap_round)
        try:
            lam, K = _metrics_cached(N, a_q)

            # ràng buộc cứng (nếu dùng)
            if (kmax is not None) and (K > int(kmax)):
                return 1e8 + (K - int(kmax)) * 1e6

            # ---- added: nếu không có cụm nào thì phạt nặng để tránh vùng tham số xấu ----
            if K <= 0:
                return 1e9

            # scalarization: F = gamma - alpha * (K / |U|)
            K_tilde = K / max(n_samples, 1)
            F = lam - alpha * K_tilde
            return -F  # mealpy minimize
        except Exception as e:
            if verbose:
                print(f"[Mapper error] N={N}, a={a_q}: {e}")
            return 1e9

    (N_lb, N_ub), (A_lb, A_ub) = bounds
    problem = {
        "obj_func": objective_function,
        "bounds": [
            FloatVar(lb=float(N_lb), ub=float(N_ub), name="N"),
            FloatVar(lb=float(A_lb), ub=float(A_ub), name="overlap"),
        ],
        "minmax": "min",
    }

    results: Dict[str, Dict[str, Union[float, int]]] = {}

    with open(result_file, file_mode, encoding="utf-8") as f:
        f.write("=== Kết quả tối ưu (gamma - alpha * K/|U|) ===\n")
        f.write(f"(alpha={alpha}, Kmax={kmax})\n\n")

        for algo_name in algorithms:
            try:
                module = importlib.import_module(f"mealpy.swarm_based.{algo_name}")
                AlgoClass = getattr(module, f"Original{algo_name}")

                # ===== EHO: thêm n_clans cố định (chọn đẹp theo pop_size) =====
                try:
                    if algo_name == "EHO":
                        if pop_size % 4 == 0:
                            n_clans = 4
                        elif pop_size % 3 == 0:
                            n_clans = 3
                        else:
                            n_clans = 2
                        model = AlgoClass(epoch=epoch, pop_size=pop_size, verbose=False, n_clans=n_clans)
                    else:
                        model = AlgoClass(epoch=epoch, pop_size=pop_size, verbose=False)
                except TypeError:
                    if algo_name == "EHO":
                        if pop_size % 4 == 0:
                            n_clans = 4
                        elif pop_size % 3 == 0:
                            n_clans = 3
                        else:
                            n_clans = 2
                        model = AlgoClass(epoch=epoch, pop_size=pop_size, n_clans=n_clans)
                    else:
                        model = AlgoClass(epoch=epoch, pop_size=pop_size)

                if hasattr(model, "verbose"):
                    model.verbose = False

                # ===== FOA: bọc objective để clamp overlap về (0,1) theo mức làm tròn =====
                def foa_objective(Xv: List[float]) -> float:
                    try:
                        N = int(round(float(Xv[0])))
                        a = float(Xv[1])
                    except Exception:
                        return 1e9

                    if N <= 1:
                        return 1e9

                    a_q = round(a, overlap_round)
                    # clamp theo số chữ số làm tròn để không bao giờ thành 0.000 hoặc 1.000
                    upper = 1.0 - (10 ** (-overlap_round))
                    lower = (10 ** (-overlap_round))
                    a_q = float(np.clip(a_q, lower, upper))

                    try:
                        lam, K = _metrics_cached(N, a_q)

                        if (kmax is not None) and (K > int(kmax)):
                            return 1e8 + (K - int(kmax)) * 1e6

                        if K <= 0:
                            return 1e9

                        K_tilde = K / max(n_samples, 1)
                        F = lam - alpha * K_tilde
                        return -F
                    except Exception as e:
                        if verbose:
                            print(f"[Mapper error][FOA] N={N}, a={a_q}: {e}")
                        return 1e9

                # ---- dùng problem_local để không ảnh hưởng thuật toán khác ----
                problem_local = dict(problem)
                if algo_name == "FOA":
                    problem_local["obj_func"] = foa_objective
                else:
                    problem_local["obj_func"] = objective_function

                t0 = time.time()
                g_best = model.solve(problem_local, seed=seed)
                total_time = time.time() - t0

                last_update_epoch = 0
                hist = getattr(model, "history", None)
                if hist is not None:
                    hist_list = getattr(hist, "list_global_best_fit", [])
                    for i in range(1, len(hist_list)):
                        if hist_list[i] < hist_list[i-1]:
                            last_update_epoch = i
                convergence_time = total_time * (last_update_epoch + 1) / max(model.epoch, 1)

                # ---- lấy nghiệm tốt nhất ----
                sol = np.array(getattr(g_best, "solution", []), dtype=float).ravel()
                if sol.size < 2:
                    raise RuntimeError(f"{algo_name} returned solution size {sol.size}, expected 2.")
                best_N = int(round(sol[0]))
                best_overlap = round(float(sol[1]), overlap_round)

                # ---- nếu là FOA, clamp overlap khi tính và khi log để không in 1.000 ----
                if algo_name == "FOA":
                    # clamp theo overlap_round để tính metrics
                    upper_calc = 1.0 - (10 ** (-overlap_round))
                    lower_calc = (10 ** (-overlap_round))
                    best_overlap = float(np.clip(best_overlap, lower_calc, upper_calc))

                # ---- lấy metrics thật tại nghiệm tối ưu ----
                best_gamma, best_K = _metrics_cached(best_N, best_overlap)
                K_tilde = best_K / max(n_samples, 1)
                objective_F = best_gamma - alpha * K_tilde
                reported_fitness = -float(g_best.target.fitness)

                results[algo_name] = {
                    "best_N": best_N,
                    "best_overlap": best_overlap,
                    "best_gamma": float(best_gamma),
                    "best_K": int(best_K),
                    "objective_F": float(objective_F),
                    "reported_fitness": float(reported_fitness),
                    "total_time": total_time,
                    "last_update_epoch": last_update_epoch,
                    "convergence_time": convergence_time,
                }

                # ---- In ra file (gồm gamma & K) ----
                f.write(f"=== {algo_name} ===\n")
                if algo_name == "EHO":
                    f.write(f"n_clans: {n_clans} (fixed)\n")
                f.write(f"Best N (n_cubes): {best_N}\n")

                # FOA: hiển thị overlap clamp theo số chữ số hiển thị (3) để tránh 1.000
                if algo_name == "FOA":
                    disp_decimals = 3
                    disp_upper = 1.0 - (10 ** (-disp_decimals))  # 0.999 nếu 3 chữ số
                    disp_lower = (10 ** (-disp_decimals))        # 0.001 nếu 3 chữ số
                    disp_overlap = float(np.clip(best_overlap, disp_lower, disp_upper))
                    f.write(f"Best overlap: {disp_overlap:.{disp_decimals}f}\n")
                else:
                    f.write(f"Best overlap: {best_overlap:.3f}\n")

                f.write(f"Best gamma (Y): {best_gamma:.3f}\n")
                f.write(f"Best K = |C|: {best_K}\n")
                f.write(f"Objective F = gamma - {alpha}*(K/|U|): {objective_F:.4f}\n")
                f.write(f"Reported fitness (minimized): {reported_fitness:.6f}\n")
                f.write(f"Last convergence epoch: {last_update_epoch}\n")
                f.write(f"Convergence time: {convergence_time:.4f} seconds\n")
                f.write(f"Total time: {total_time:.4f} seconds\n\n")

                if verbose:
                    extra = f" n_clans={n_clans}" if algo_name == "EHO" else ""
                    print(f"[{algo_name}{extra}] N={best_N}, overlap={best_overlap:.3f}, "
                          f"gamma={best_gamma:.3f}, K={best_K}, F={objective_F:.4f}, "
                          f"last_epoch={last_update_epoch}, "
                          f"conv_time={convergence_time:.4f}s, total={total_time:.4f}s")

            except Exception as e:
                if verbose:
                    print(f"Algorithm {algo_name} error: {e}")
                f.write(f"=== {algo_name} ===\n")
                f.write(f"Error: {e}\n\n")

                results[algo_name] = {
                    "best_N": -1,
                    "best_overlap": -1.0,
                    "best_gamma": float("nan"),
                    "best_K": -1,
                    "objective_F": float("nan"),
                    "reported_fitness": float("nan"),
                    "total_time": -1.0,
                    "last_update_epoch": -1,
                    "convergence_time": -1.0,
                }

    return results
