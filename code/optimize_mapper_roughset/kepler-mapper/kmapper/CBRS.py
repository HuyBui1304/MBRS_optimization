# CBRS.py
import numpy as np
from collections import defaultdict

def compute_apr_and_gamma(covering, y):
    n = len(y)
    classes = np.unique(y)
    apr = {cls: set() for cls in classes}
    for K in covering:
        K_labels = y[list(K)]
        for cls in classes:
            if np.all(K_labels == cls):
                apr[cls].update(K)
                break
    gamma = sum(len(apr[cls]) for cls in classes) / n
    return gamma

def build_derived_coverings(C, X):
    C_of_x = defaultdict(list)
    for K in C:
        for x in K:
            C_of_x[x].append(set(K))

    C1, C2, C3, C4 = set(), set(), set(), set()

    for x in range(len(X)):
        neighborhoods = C_of_x[x]
        if not neighborhoods:
            continue

        md_x = [K for K in neighborhoods if all(not (S < K) for S in neighborhoods)]
        MD_x = [K for K in neighborhoods if all(not (K < S) for S in neighborhoods)]

        if md_x:
            C1.update(frozenset(K) for K in md_x)
            C3.add(frozenset(set.intersection(*map(set, md_x))))
        if MD_x:
            C2.update(frozenset(K) for K in MD_x)
            C4.add(frozenset(set.union(*map(set, MD_x))))

    C_frozen = [frozenset(K) for K in C]
    C_cap = []
    for K in C_frozen:
        rest = [S for S in C_frozen if S != K and K.issuperset(S)]
        if not rest or set.intersection(*map(set, rest)) != set(K):
            C_cap.append(K)

    C_union = []
    for K in C_frozen:
        rest = [S for S in C_frozen if S != K and K.issubset(S)]
        if not rest or set.union(*map(set, rest)) != set(K): 
            C_union.append(K)

    return (
        [set(K) for K in C1],
        [set(K) for K in C2],
        [set(K) for K in C3],
        [set(K) for K in C4],
        [set(K) for K in C_cap],
        [set(K) for K in C_union]
    )

import numpy as np

def lower_approx_counts(C, y):
    """
    Tính lower-approx của từng lớp theo covering C.
    Lower-approx lớp c là hợp các blocks trong C mà tất cả phần tử đều có nhãn c.
    Trả về dict: {class_value: (selected_count, total_count)}.
    """
    y = np.asarray(y)
    classes, totals = np.unique(y, return_counts=True)
    class2total = dict(zip(classes, totals))

    class2selected_indices = {c: set() for c in classes}
    for block in C:  
        if not block:
            continue
        block_labels = set(y[list(block)])
        if len(block_labels) == 1:
            c = next(iter(block_labels))
            class2selected_indices[c].update(block)

    # đếm
    out = {}
    for c in classes:
        sel = len(class2selected_indices[c])
        tot = class2total[c]
        out[c] = (sel, tot)
    return out

def add_selection_cols(row_dict, prefix, C, y):
    """
    Thêm các cột dạng f"{prefix}_cls{c}" = "sel/total" vào row_dict
    cho mỗi lớp c trong y, dựa trên covering C.
    """
    stats = lower_approx_counts(C, y)
    for c, (sel, tot) in stats.items():
        row_dict[f"{prefix}_cls{c}"] = f"{sel}/{tot}"
    return row_dict