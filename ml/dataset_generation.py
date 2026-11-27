import csv
import random
import statistics
import time

from pathlib import Path

from solver.cdcl import CDCLSolver
from features.feature_extraction import extract_cnf_features


HEURISTICS = [
    "first",
    "dlis",
    "jeroslow_wang",
    "vsids"
]


def generate_random_cnf(
    num_variables,
    num_clauses,
    rng=None,
    min_clause_length=1,
    max_clause_length=4
):
    """
    Generate a random CNF formula.

    Each clause contains randomly selected variables with
    randomly selected positive or negative polarities.

    Returns:
        List of clauses, where each literal is a signed integer.
    """

    if isinstance(num_variables, bool) or not isinstance(num_variables, int):
        raise TypeError("num_variables must be an integer")

    if isinstance(num_clauses, bool) or not isinstance(num_clauses, int):
        raise TypeError("num_clauses must be an integer")

    if num_variables < 1:
        raise ValueError("num_variables must be at least 1")

    if num_clauses < 0:
        raise ValueError("num_clauses cannot be negative")

    if min_clause_length < 1:
        raise ValueError("min_clause_length must be at least 1")

    if max_clause_length < min_clause_length:
        raise ValueError("Invalid clause length range")

    if rng is None:
        rng = random.Random()

    effective_max_length = min(max_clause_length, num_variables)

    clauses = []

    for _ in range(num_clauses):

        clause_length = rng.randint(
            min_clause_length,
            effective_max_length
        )

        variables = rng.sample(
            range(1, num_variables + 1),
            clause_length
        )

        clause = []

        for variable in variables:

            if rng.choice([True, False]):
                clause.append(variable)
            else:
                clause.append(-variable)

        clauses.append(clause)

    return clauses


def benchmark_heuristic(
    num_variables,
    clauses,
    strategy,
    repetitions=1
):
    """
    Run one branching heuristic on a CNF formula.

    Multiple repetitions are supported to reduce timing noise.

    Returns:
        Dictionary containing median runtime and solver statistics.
    """

    if strategy not in HEURISTICS:
        raise ValueError(f"Unknown heuristic: {strategy}")

    if repetitions < 1:
        raise ValueError("repetitions must be at least 1")

    runtimes = []
    results = []

    for _ in range(repetitions):

        solver = CDCLSolver(
            num_variables=num_variables,
            clauses=clauses,
            strategy=strategy
        )

        start_time = time.perf_counter()

        result = solver.solve()

        elapsed_time = time.perf_counter() - start_time

        runtimes.append(elapsed_time)
        results.append(result)

    statuses = {result["status"] for result in results}

    if len(statuses) != 1:
        raise RuntimeError(
            f"Heuristic {strategy} produced inconsistent results"
        )

    median_result = {}

    statistic_keys = [
        "decisions",
        "conflicts",
        "propagations",
        "learned_clauses",
        "backtracks"
    ]

    for key in statistic_keys:

        median_result[key] = statistics.median(
            result[key] for result in results
        )

    median_result["status"] = results[0]["status"]
    median_result["runtime_seconds"] = statistics.median(runtimes)

    return median_result


def evaluate_cnf_instance(
    num_variables,
    clauses,
    repetitions=1
):
    """
    Evaluate all available branching heuristics on one CNF instance.

    Returns:
        A dictionary containing:
        - CNF structural features
        - Performance statistics for every heuristic
        - Best-performing heuristic
    """

    features = extract_cnf_features(
        num_variables,
        clauses
    )

    row = features.copy()

    heuristic_results = {}

    for strategy in HEURISTICS:

        result = benchmark_heuristic(
            num_variables,
            clauses,
            strategy,
            repetitions
        )

        heuristic_results[strategy] = result

        # Store performance statistics in the dataset.
        row[f"{strategy}_runtime_seconds"] = result["runtime_seconds"]
        row[f"{strategy}_decisions"] = result["decisions"]
        row[f"{strategy}_conflicts"] = result["conflicts"]
        row[f"{strategy}_propagations"] = result["propagations"]
        row[f"{strategy}_learned_clauses"] = result["learned_clauses"]
        row[f"{strategy}_backtracks"] = result["backtracks"]
        row[f"{strategy}_status"] = result["status"]

    # All heuristics must produce the same SAT/UNSAT result.
    statuses = {
        result["status"]
        for result in heuristic_results.values()
    }

    if len(statuses) != 1:
        raise RuntimeError(
            "Different heuristics produced inconsistent SAT results"
        )

    # Select the heuristic with the lowest median solving time.
    # Deterministic secondary criteria resolve exact runtime ties.
    best_heuristic = min(
        HEURISTICS,
        key=lambda strategy: (
            heuristic_results[strategy]["runtime_seconds"],
            heuristic_results[strategy]["conflicts"],
            heuristic_results[strategy]["decisions"],
            HEURISTICS.index(strategy)
        )
    )

    row["best_heuristic"] = best_heuristic
    row["sat_status"] = next(iter(statuses))

    return row


def generate_dataset(
    num_instances=20,
    min_variables=5,
    max_variables=15,
    min_clause_ratio=1.5,
    max_clause_ratio=4.0,
    repetitions=1,
    seed=42,
    output_path="data/heuristic_dataset.csv"
):
    """
    Generate a dataset by creating random CNF instances and
    benchmarking all branching heuristics.

    The resulting CSV contains structural features, heuristic
    performance statistics, and the best heuristic label.
    """

    if num_instances < 1:
        raise ValueError("num_instances must be at least 1")

    if min_variables < 1 or max_variables < min_variables:
        raise ValueError("Invalid variable count range")

    if min_clause_ratio <= 0 or max_clause_ratio < min_clause_ratio:
        raise ValueError("Invalid clause ratio range")

    if repetitions < 1:
        raise ValueError("repetitions must be at least 1")

    rng = random.Random(seed)

    dataset = []

    for instance_index in range(num_instances):

        num_variables = rng.randint(
            min_variables,
            max_variables
        )

        clause_ratio = rng.uniform(
            min_clause_ratio,
            max_clause_ratio
        )

        num_clauses = max(
            1,
            round(num_variables * clause_ratio)
        )

        clauses = generate_random_cnf(
            num_variables=num_variables,
            num_clauses=num_clauses,
            rng=rng
        )

        print(
            f"\nInstance {instance_index + 1}/{num_instances}"
            f" | Variables: {num_variables}"
            f" | Clauses: {num_clauses}"
        )

        row = evaluate_cnf_instance(
            num_variables=num_variables,
            clauses=clauses,
            repetitions=repetitions
        )

        row["instance_id"] = instance_index + 1

        dataset.append(row)

        print(
            "Best heuristic:",
            row["best_heuristic"],
            "| SAT status:",
            row["sat_status"]
        )

    # Put instance_id first and the target label last.
    fieldnames = [
        "instance_id",
        *[
            key for key in dataset[0]
            if key not in ("instance_id", "best_heuristic")
        ],
        "best_heuristic"
    ]

    output_file = Path(output_path)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(dataset)

    print("\n====================================")
    print("DATASET GENERATION COMPLETED")
    print("====================================")
    print("Instances generated:", len(dataset))
    print("Output file:", output_file)
    print("====================================")

    return dataset


if __name__ == "__main__":

    generate_dataset(
        num_instances=20,
        min_variables=5,
        max_variables=15,
        min_clause_ratio=1.5,
        max_clause_ratio=4.0,
        repetitions=1,
        seed=42,
        output_path="data/heuristic_dataset.csv"
    )
    