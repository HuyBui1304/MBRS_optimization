"""Summarize the best PSO run from Mapper result logs."""

from __future__ import annotations

import argparse
import re
import statistics
from dataclasses import dataclass
from pathlib import Path


DEFAULT_MAPPER_DIR = (
    Path(__file__).resolve().parent / "code" / "optimize_mapper_roughset" / "mapper"
)
DEFAULT_DATASETS = ("iris", "wine", "breastcancer", "lungcancer", "heart", "patient")

PSO_PATTERN = re.compile(
    r"=== PSO ===\s+"
    r"Best N \(n_cubes\): (?P<n_cubes>\d+)\s+"
    r"Best overlap: (?P<overlap>[\d.]+)\s+"
    r"Best gamma \(Y\): (?P<gamma>[\d.]+)\s+"
    r"Best K = \|C\|: (?P<k>\d+)\s+"
    r"Objective F = gamma - [\d.]+\*\(K/\|U\|\): (?P<objective_f>[\d.]+)\s+"
    r"Reported fitness.*?\s+"
    r"Last convergence epoch: (?P<convergence_epoch>\d+)\s+"
    r"Convergence time: (?P<convergence_time>[\d.]+) seconds\s+"
    r"Total time: (?P<total_time>[\d.]+) seconds",
    re.DOTALL,
)


@dataclass(frozen=True)
class PsoResult:
    run_number: str
    n_cubes: int
    overlap: float
    gamma: float
    k: int
    objective_f: float
    convergence_epoch: int
    convergence_time: float
    total_time: float
    source_file: Path


def run_number_from_path(file_path: Path, dataset: str) -> str:
    match = re.fullmatch(rf"result_{re.escape(dataset)}(\d*)", file_path.stem)
    if not match:
        return "1"
    return match.group(1) or "1"


def parse_pso_result(file_path: Path, dataset: str) -> PsoResult | None:
    content = file_path.read_text(encoding="utf-8")
    match = PSO_PATTERN.search(content)
    if match is None:
        return None

    values = match.groupdict()
    return PsoResult(
        run_number=run_number_from_path(file_path, dataset),
        n_cubes=int(values["n_cubes"]),
        overlap=float(values["overlap"]),
        gamma=float(values["gamma"]),
        k=int(values["k"]),
        objective_f=float(values["objective_f"]),
        convergence_epoch=int(values["convergence_epoch"]),
        convergence_time=float(values["convergence_time"]),
        total_time=float(values["total_time"]),
        source_file=file_path,
    )


def collect_results(
    mapper_dir: Path,
    datasets: tuple[str, ...] = DEFAULT_DATASETS,
) -> dict[str, list[PsoResult]]:
    results: dict[str, list[PsoResult]] = {dataset: [] for dataset in datasets}

    for dataset in datasets:
        for file_path in sorted(mapper_dir.glob(f"result_{dataset}*.txt")):
            parsed = parse_pso_result(file_path, dataset)
            if parsed is not None:
                results[dataset].append(parsed)

    return results


def best_result(results: list[PsoResult]) -> PsoResult:
    return max(results, key=lambda result: (result.objective_f, -result.total_time))


def print_summary(results_by_dataset: dict[str, list[PsoResult]]) -> None:
    print("=" * 100)
    print("KET QUA TOT NHAT CUA PSO CHO TUNG BO DU LIEU")
    print("=" * 100)
    print()
    print(
        f"{'Dataset':<15} {'N':<8} {'p':<10} {'yc':<10} "
        f"{'|C|':<8} {'Ttime':<12} {'F':<10}"
    )
    print("=" * 100)

    for dataset, results in results_by_dataset.items():
        if not results:
            continue

        data = best_result(results)
        print(
            f"{dataset.upper():<15} "
            f"{data.n_cubes:<8} "
            f"{data.overlap:<10.4f} "
            f"{data.gamma:<10.4f} "
            f"{data.k:<8} "
            f"{data.total_time:<12.4f} "
            f"{data.objective_f:<10.6f}"
        )

    print("=" * 100)


def print_details(results_by_dataset: dict[str, list[PsoResult]]) -> None:
    print("\n\n" + "=" * 100)
    print("CHI TIET KET QUA TOT NHAT CUA TUNG BO DU LIEU")
    print("=" * 100)

    for dataset, results in results_by_dataset.items():
        if not results:
            continue

        data = best_result(results)
        objectives = [result.objective_f for result in results]

        print(f"\n{'=' * 100}")
        print(f"Dataset: {dataset.upper()}")
        print(f"{'=' * 100}")
        print(f"Lan chay tot nhat: {data.run_number}")
        print(f"  - Best N (n_cubes)         : {data.n_cubes}")
        print(f"  - Best overlap             : {data.overlap:.3f}")
        print(f"  - Best gamma               : {data.gamma:.4f}")
        print(f"  - |C| (Best K)             : {data.k}")
        print(f"  - Objective F              : {data.objective_f:.6f}")
        print(f"  - Last convergence epoch   : {data.convergence_epoch}")
        print(f"  - Convergence time         : {data.convergence_time:.4f} seconds")
        print(f"  - Total time               : {data.total_time:.4f} seconds")

        print(f"\nThong ke {len(results)} lan chay:")
        print(f"  - Trung binh Objective F   : {statistics.fmean(objectives):.6f}")
        print(f"  - Tot nhat                 : {max(objectives):.6f}")
        print(f"  - Te nhat                  : {min(objectives):.6f}")
        print(f"  - Do lech chuan            : {statistics.pstdev(objectives):.6f}")

    print("\n" + "=" * 100)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize the best PSO run from result_*.txt logs."
    )
    parser.add_argument(
        "--mapper-dir",
        type=Path,
        default=DEFAULT_MAPPER_DIR,
        help="Directory containing result_*.txt files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_by_dataset = collect_results(args.mapper_dir)
    print_summary(results_by_dataset)
    print_details(results_by_dataset)


if __name__ == "__main__":
    main()
