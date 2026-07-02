import os
import re
from pathlib import Path

# Đường dẫn đến thư mục chứa các file kết quả
mapper_dir = Path(__file__).resolve().parent / "code" / "optimize_mapper_roughset" / "mapper"

# Danh sách các bộ dữ liệu
datasets = ['iris', 'wine', 'breastcancer', 'lungcancer', 'heart', 'patient']

# Dictionary để lưu kết quả
results = {dataset: {} for dataset in datasets}

# Đọc tất cả các file
for dataset in datasets:
    # Tìm tất cả các file của dataset này
    files = list(mapper_dir.glob(f'result_{dataset}*.txt'))

    for file_path in files:
        # Xác định số lần chạy từ tên file
        filename = file_path.stem  # Lấy tên file không có extension
        match = re.search(r'result_' + dataset + r'(\d+)?', filename)

        if match:
            run_number = match.group(1) if match.group(1) else '1'
        else:
            run_number = '1'

        # Đọc file và tìm kết quả PSO
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

            # Tìm phần PSO với tất cả thông tin
            pso_pattern = r'=== PSO ===\s+' \
                         r'Best N \(n_cubes\): (\d+)\s+' \
                         r'Best overlap: ([\d.]+)\s+' \
                         r'Best gamma \(Y\): ([\d.]+)\s+' \
                         r'Best K = \|C\|: (\d+)\s+' \
                         r'Objective F = gamma - [\d.]+\*\(K/\|U\|\): ([\d.]+)\s+' \
                         r'Reported fitness.*?\s+' \
                         r'Last convergence epoch: (\d+)\s+' \
                         r'Convergence time: ([\d.]+) seconds\s+' \
                         r'Total time: ([\d.]+) seconds'

            pso_match = re.search(pso_pattern, content, re.DOTALL)

            if pso_match:
                results[dataset][run_number] = {
                    'n_cubes': int(pso_match.group(1)),
                    'overlap': float(pso_match.group(2)),
                    'gamma': float(pso_match.group(3)),
                    'K': int(pso_match.group(4)),
                    'objective_f': float(pso_match.group(5)),
                    'convergence_epoch': int(pso_match.group(6)),
                    'convergence_time': float(pso_match.group(7)),
                    'total_time': float(pso_match.group(8))
                }

# In kết quả - Lần chạy tốt nhất
print("=" * 100)
print("KẾT QUẢ TỐT NHẤT CỦA PSO CHO TỪNG BỘ DỮ LIỆU")
print("=" * 100)
print()
print(f"{'Dataset':<15} {'N':<8} {'p':<10} {'yc':<10} {'|C|':<8} {'Ttime':<12} {'F':<10}")
print("=" * 100)

for dataset in datasets:
    if results[dataset]:
        # Tìm lần chạy có objective_f tốt nhất (cao nhất)
        best_run = max(results[dataset].items(), key=lambda x: x[1]['objective_f'])
        run_number = best_run[0]
        data = best_run[1]

        print(f"{dataset.upper():<15} "
              f"{data['n_cubes']:<8} "
              f"{data['overlap']:<10.4f} "
              f"{data['gamma']:<10.4f} "
              f"{data['K']:<8} "
              f"{data['total_time']:<12.4f} "
              f"{data['objective_f']:<10.6f}")

print("=" * 100)

# In chi tiết từng dataset
print("\n\n" + "=" * 100)
print("CHI TIẾT KẾT QUẢ TỐT NHẤT CỦA TỪNG BỘ DỮ LIỆU")
print("=" * 100)

for dataset in datasets:
    if results[dataset]:
        print(f"\n{'='*100}")
        print(f"Dataset: {dataset.upper()}")
        print(f"{'='*100}")

        # Tìm lần chạy tốt nhất
        best_run = max(results[dataset].items(), key=lambda x: x[1]['objective_f'])
        run_number = best_run[0]
        data = best_run[1]

        print(f"Lần chạy tốt nhất: {run_number}")
        print(f"  - p* (Best N - n_cubes)    : {data['n_cubes']}")
        print(f"  - Best overlap             : {data['overlap']:.3f}")
        print(f"  - γ (Best gamma)           : {data['gamma']:.4f}")
        print(f"  - |C| (Best K)             : {data['K']}")
        print(f"  - Objective F (Fb)         : {data['objective_f']:.6f}")
        print(f"  - Last convergence epoch   : {data['convergence_epoch']}")
        print(f"  - Convergence time         : {data['convergence_time']:.4f} seconds")
        print(f"  - Total time (Ttime)       : {data['total_time']:.4f} seconds")

        # Thống kê tất cả các lần chạy
        print(f"\nThống kê 10 lần chạy:")
        all_objectives = [v['objective_f'] for v in results[dataset].values()]
        print(f"  - Trung bình Objective F   : {sum(all_objectives)/len(all_objectives):.6f}")
        print(f"  - Tốt nhất                 : {max(all_objectives):.6f}")
        print(f"  - Tệ nhất                  : {min(all_objectives):.6f}")
        print(f"  - Độ lệch chuẩn            : {(sum((x - sum(all_objectives)/len(all_objectives))**2 for x in all_objectives)/len(all_objectives))**0.5:.6f}")

print("\n" + "=" * 100)
