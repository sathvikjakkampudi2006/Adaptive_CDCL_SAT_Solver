import csv
import statistics
import sys
import time
from pathlib import Path

# Add the project root to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from solver.cnf_parser import CNFParser
from solver.cdcl import CDCLSolver


BENCHMARK_DIR = PROJECT_ROOT / "data" / "gbd_benchmarks"
OUTPUT_FILE = PROJECT_ROOT / "data" / "propagation_comparison.csv"

BENCHMARK_PATTERN = "*Break_unsat_04_03*.cnf"

PROPAGATION_METHODS = ["scan", "watched"]

REPETITIONS = 5

STRATEGY = "first"


def find_benchmark():
    matches = sorted(BENCHMARK_DIR.glob(BENCHMARK_PATTERN))

    if not matches:
        raise FileNotFoundError(
            f"No benchmark matching {BENCHMARK_PATTERN} "
            f"was found in {BENCHMARK_DIR}"
        )

    return matches[0]


def run_benchmark(num_variables, clauses, propagation):
    solver = CDCLSolver(
        num_variables,
        clauses,
        strategy=STRATEGY,
        propagation=propagation
    )

    start_time = time.perf_counter()
    result = solver.solve()
    elapsed_time = time.perf_counter() - start_time

    return {
        "status": result["status"],
        "runtime_seconds": elapsed_time,
        "decisions": result["decisions"],
        "conflicts": result["conflicts"],
        "propagations": result["propagations"],
        "learned_clauses": result["learned_clauses"],
        "backtracks": result["backtracks"],
    }


def main():
    benchmark_path = find_benchmark()

    print("=" * 65)
    print("SCAN VS WATCHED PROPAGATION BENCHMARK")
    print("=" * 65)

    print("Benchmark:", benchmark_path.name)
    print("Repetitions:", REPETITIONS)
    print("Branching heuristic:", STRATEGY)

    parser = CNFParser()
    parsed = parser.parse_file(benchmark_path)

    num_variables = parsed["num_variables"]
    clauses = parsed["clauses"]

    print("Variables:", num_variables)
    print("Clauses:", len(clauses))

    records = []

    for method in PROPAGATION_METHODS:
        print(f"\nRunning {method.upper()} propagation...")

        results = []

        for repetition in range(REPETITIONS):
            result = run_benchmark(
                num_variables,
                clauses,
                method
            )

            results.append(result)

            print(
                f"Run {repetition + 1}/{REPETITIONS}: "
                f"status={result['status']}, "
                f"time={result['runtime_seconds']:.6f}s, "
                f"conflicts={result['conflicts']}"
            )

        statuses = {result["status"] for result in results}

        if len(statuses) != 1:
            raise RuntimeError(
                f"Inconsistent results for {method}: {statuses}"
            )

        records.append({
            "benchmark": benchmark_path.name,
            "propagation": method,
            "heuristic": STRATEGY,
            "repetitions": REPETITIONS,
            "status": results[0]["status"],
            "median_runtime_seconds": statistics.median(
                r["runtime_seconds"] for r in results
            ),
            "median_decisions": statistics.median(
                r["decisions"] for r in results
            ),
            "median_conflicts": statistics.median(
                r["conflicts"] for r in results
            ),
            "median_propagations": statistics.median(
                r["propagations"] for r in results
            ),
            "median_learned_clauses": statistics.median(
                r["learned_clauses"] for r in results
            ),
            "median_backtracks": statistics.median(
                r["backtracks"] for r in results
            ),
        })

    if records[0]["status"] != records[1]["status"]:
        raise RuntimeError(
            "Scan and watched propagation produced different results."
        )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys())
        )
        writer.writeheader()
        writer.writerows(records)

    print("\n" + "=" * 65)
    print("FINAL COMPARISON")
    print("=" * 65)

    for record in records:
        print(f"\n{record['propagation'].upper()}")

        for key, value in record.items():
            if key not in ("benchmark", "propagation", "heuristic"):
                print(f"{key}: {value}")

    scan_time = records[0]["median_runtime_seconds"]
    watched_time = records[1]["median_runtime_seconds"]

    if watched_time > 0:
        print(
            f"\nWatched propagation speedup: "
            f"{scan_time / watched_time:.3f}x"
        )

    print("\nCSV saved to:", OUTPUT_FILE)
    print("Benchmark completed successfully.")


if __name__ == "__main__":
    main()
    