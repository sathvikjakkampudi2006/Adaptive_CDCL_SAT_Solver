import csv
import random
import statistics
import time

from collections import Counter
from pathlib import Path

from solver.cdcl import CDCLSolver
from features.feature_extraction import extract_cnf_features


HEURISTICS = [
    "first",
    "dlis",
    "jeroslow_wang",
    "vsids"
]


STATISTIC_KEYS = [
    "decisions",
    "conflicts",
    "propagations",
    "learned_clauses",
    "backtracks"
]


def validate_integer(value, name, minimum=None):

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")

    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def generate_random_cnf(
    num_variables,
    num_clauses,
    rng=None,
    min_clause_length=1,
    max_clause_length=4
):

    validate_integer(num_variables, "num_variables", 1)
    validate_integer(num_clauses, "num_clauses", 0)
    validate_integer(min_clause_length, "min_clause_length", 1)
    validate_integer(max_clause_length, "max_clause_length", 1)

    if min_clause_length > max_clause_length:
        raise ValueError("Invalid clause length range")

    if min_clause_length > num_variables:
        raise ValueError(
            "Minimum clause length cannot exceed number of variables"
        )

    if rng is None:
        rng = random.Random()

    effective_max_length = min(
        max_clause_length,
        num_variables
    )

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

            literal = (
                variable
                if rng.choice([True, False])
                else -variable
            )

            clause.append(literal)

        clauses.append(clause)

    return clauses


def generate_planted_sat_cnf(
    num_variables,
    num_clauses,
    rng=None,
    min_clause_length=1,
    max_clause_length=4
):

    validate_integer(num_variables, "num_variables", 1)
    validate_integer(num_clauses, "num_clauses", 0)
    validate_integer(min_clause_length, "min_clause_length", 1)
    validate_integer(max_clause_length, "max_clause_length", 1)

    if min_clause_length > max_clause_length:
        raise ValueError("Invalid clause length range")

    if min_clause_length > num_variables:
        raise ValueError(
            "Minimum clause length cannot exceed number of variables"
        )

    if rng is None:
        rng = random.Random()

    effective_max_length = min(
        max_clause_length,
        num_variables
    )

    assignment = {
        variable: rng.choice([True, False])
        for variable in range(1, num_variables + 1)
    }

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

            literal = (
                variable
                if rng.choice([True, False])
                else -variable
            )

            clause.append(literal)

        satisfied = any(
            (
                assignment[abs(literal)]
                if literal > 0
                else not assignment[abs(literal)]
            )
            for literal in clause
        )

        if not satisfied:
            clause[0] = -clause[0]

        clauses.append(clause)

    return clauses, assignment


def verify_assignment(clauses, assignment):

    for clause in clauses:

        satisfied = any(
            (
                assignment[abs(literal)]
                if literal > 0
                else not assignment[abs(literal)]
            )
            for literal in clause
        )

        if not satisfied:
            return False

    return True


def benchmark_heuristic(
    num_variables,
    clauses,
    strategy,
    repetitions=5
):

    if strategy not in HEURISTICS:
        raise ValueError(f"Unknown heuristic: {strategy}")

    validate_integer(repetitions, "repetitions", 1)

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

    statuses = {
        result["status"]
        for result in results
    }

    if len(statuses) != 1:
        raise RuntimeError(
            f"Heuristic {strategy} produced inconsistent results"
        )

    median_result = {}

    for key in STATISTIC_KEYS:

        median_result[key] = statistics.median(
            result[key]
            for result in results
        )

    median_result["status"] = results[0]["status"]

    median_result["runtime_seconds"] = statistics.median(
        runtimes
    )

    return median_result


def evaluate_cnf_instance(
    num_variables,
    clauses,
    repetitions=5,
    instance_type="random_cnf"
):

    features = extract_cnf_features(
        num_variables,
        clauses
    )

    row = features.copy()

    row["instance_type"] = instance_type

    heuristic_results = {}

    for strategy in HEURISTICS:

        result = benchmark_heuristic(
            num_variables,
            clauses,
            strategy,
            repetitions
        )

        heuristic_results[strategy] = result

        row[f"{strategy}_runtime_seconds"] = (
            result["runtime_seconds"]
        )

        for key in STATISTIC_KEYS:
            row[f"{strategy}_{key}"] = result[key]

        row[f"{strategy}_status"] = result["status"]

    statuses = {
        result["status"]
        for result in heuristic_results.values()
    }

    if len(statuses) != 1:
        raise RuntimeError(
            "Different heuristics produced inconsistent SAT results"
        )

    best_heuristic = min(
        HEURISTICS,
        key=lambda strategy: (
            heuristic_results[strategy]["runtime_seconds"],
            heuristic_results[strategy]["conflicts"],
            heuristic_results[strategy]["decisions"],
            heuristic_results[strategy]["propagations"],
            HEURISTICS.index(strategy)
        )
    )

    row["sat_status"] = next(iter(statuses))
    row["best_heuristic"] = best_heuristic

    return row


def generate_dataset(
    num_instances=40,
    min_variables=8,
    max_variables=14,
    min_clause_ratio=2.5,
    max_clause_ratio=4.5,
    min_clause_length=1,
    max_clause_length=4,
    repetitions=5,
    seed=42,
    output_path="data/heuristic_dataset.csv"
):

    validate_integer(num_instances, "num_instances", 1)
    validate_integer(min_variables, "min_variables", 4)
    validate_integer(max_variables, "max_variables", 4)
    validate_integer(repetitions, "repetitions", 1)

    if max_variables < min_variables:
        raise ValueError("Invalid variable count range")

    if min_clause_ratio <= 0:
        raise ValueError("min_clause_ratio must be positive")

    if max_clause_ratio < min_clause_ratio:
        raise ValueError("Invalid clause ratio range")

    if min_clause_length < 1:
        raise ValueError("min_clause_length must be at least 1")

    if max_clause_length < min_clause_length:
        raise ValueError("Invalid clause length range")

    if min_clause_length > min_variables:
        raise ValueError(
            "Minimum clause length cannot exceed minimum variable count"
        )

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

        if instance_index % 2 == 0:

            instance_type = "random_cnf"

            clauses = generate_random_cnf(
                num_variables,
                num_clauses,
                rng,
                min_clause_length,
                max_clause_length
            )

        else:

            instance_type = "planted_sat"

            clauses, hidden_assignment = generate_planted_sat_cnf(
                num_variables,
                num_clauses,
                rng,
                min_clause_length,
                max_clause_length
            )

            if not verify_assignment(clauses, hidden_assignment):
                raise RuntimeError(
                    "Planted assignment verification failed"
                )

        print(
            f"\nInstance {instance_index + 1}/{num_instances}"
            f" | Type: {instance_type}"
            f" | Variables: {num_variables}"
            f" | Clauses: {num_clauses}"
        )

        row = evaluate_cnf_instance(
            num_variables,
            clauses,
            repetitions,
            instance_type
        )

        row["instance_id"] = instance_index + 1

        dataset.append(row)

        print(
            f"SAT status: {row['sat_status']}"
            f" | Best heuristic: {row['best_heuristic']}"
        )

    fieldnames = [
        "instance_id",
        *[
            key
            for key in dataset[0]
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

    print("Total instances:", len(dataset))
    print("Output file:", output_file)

    print("\nSAT/UNSAT distribution:")

    for name, count in Counter(
        row["sat_status"] for row in dataset
    ).items():
        print(name, count)

    print("\nBest heuristic distribution:")

    counts = Counter(
        row["best_heuristic"] for row in dataset
    )

    for strategy in HEURISTICS:
        print(strategy, counts[strategy])

    print("====================================")

    return dataset


if __name__ == "__main__":

    generate_dataset(
        num_instances=40,
        min_variables=8,
        max_variables=14,
        min_clause_ratio=2.5,
        max_clause_ratio=4.5,
        min_clause_length=1,
        max_clause_length=4,
        repetitions=5,
        seed=42,
        output_path="data/heuristic_dataset.csv"
    )
    