import argparse
import csv
import os
import random
import statistics
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from features.feature_extraction import extract_cnf_features
from solver.cdcl import CDCLSolver

HEURISTICS = [
    "first",
    "dlis",
    "jeroslow_wang",
    "vsids",
]

STATISTIC_KEYS = [
    "decisions",
    "conflicts",
    "propagations",
    "learned_clauses",
    "backtracks",
]

DEFAULT_OUTPUT_PATH = "data/heuristic_dataset.csv"


def validate_integer(value, name, minimum=None):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")


def validate_clause_generation_parameters(
    num_variables,
    num_clauses,
    min_clause_length,
    max_clause_length,
):
    validate_integer(num_variables, "num_variables", 1)
    validate_integer(num_clauses, "num_clauses", 0)
    validate_integer(min_clause_length, "min_clause_length", 1)
    validate_integer(max_clause_length, "max_clause_length", 1)

    if min_clause_length > max_clause_length:
        raise ValueError("Invalid clause length range")
    if min_clause_length > num_variables:
        raise ValueError("Minimum clause length cannot exceed number of variables")


def generate_random_cnf(
    num_variables,
    num_clauses,
    rng=None,
    min_clause_length=1,
    max_clause_length=6,
    pos_prob=0.5,
):
    validate_clause_generation_parameters(
        num_variables,
        num_clauses,
        min_clause_length,
        max_clause_length,
    )
    if rng is None:
        rng = random.Random()

    effective_max_length = min(max_clause_length, num_variables)
    clauses = []

    for _ in range(num_clauses):
        clause_length = rng.randint(min_clause_length, effective_max_length)
        variables = rng.sample(range(1, num_variables + 1), clause_length)
        clause = [
            variable if rng.random() < pos_prob else -variable
            for variable in variables
        ]
        clauses.append(clause)

    return clauses


def generate_planted_sat_cnf(
    num_variables,
    num_clauses,
    rng=None,
    min_clause_length=1,
    max_clause_length=6,
):
    validate_clause_generation_parameters(
        num_variables,
        num_clauses,
        min_clause_length,
        max_clause_length,
    )
    if rng is None:
        rng = random.Random()

    effective_max_length = min(max_clause_length, num_variables)
    assignment = {
        variable: rng.choice([True, False])
        for variable in range(1, num_variables + 1)
    }

    clauses = []
    for _ in range(num_clauses):
        clause_length = rng.randint(min_clause_length, effective_max_length)
        variables = rng.sample(range(1, num_variables + 1), clause_length)
        clause = [
            variable if rng.choice([True, False]) else -variable
            for variable in variables
        ]
        if not any(
            assignment[abs(lit)] if lit > 0 else not assignment[abs(lit)]
            for lit in clause
        ):
            clause[0] = -clause[0]
        clauses.append(clause)

    return clauses, assignment


def generate_graph_coloring_cnf(num_vertices, num_colors, rng):
    """Encode k-coloring on a random graph into CNF."""
    num_vertices = max(4, num_vertices)
    num_colors = max(3, min(5, num_colors))
    num_variables = num_vertices * num_colors

    def var_id(v, c):
        return (v - 1) * num_colors + c

    clauses = []

    for v in range(1, num_vertices + 1):
        clauses.append([var_id(v, c) for c in range(1, num_colors + 1)])

    for v in range(1, num_vertices + 1):
        for c1 in range(1, num_colors + 1):
            for c2 in range(c1 + 1, num_colors + 1):
                clauses.append([-var_id(v, c1), -var_id(v, c2)])

    edge_prob = rng.uniform(0.15, 0.40)
    for u in range(1, num_vertices + 1):
        for v in range(u + 1, num_vertices + 1):
            if rng.random() < edge_prob:
                for c in range(1, num_colors + 1):
                    clauses.append([-var_id(u, c), -var_id(v, c)])

    return num_variables, clauses


def generate_variable_xor_cnf(num_variables, num_bg_clauses, num_xor_blocks, rng):
    """Mix variable-length background clauses (2..6) with k-variable XOR blocks (k in 3..5)."""
    clauses = generate_random_cnf(
        num_variables=num_variables,
        num_clauses=num_bg_clauses,
        rng=rng,
        min_clause_length=2,
        max_clause_length=min(6, num_variables),
    )

    for _ in range(num_xor_blocks):
        k = rng.randint(3, min(5, num_variables))
        if k < 3:
            break
        vars_k = rng.sample(range(1, num_variables + 1), k)
        target_parity = rng.choice([0, 1])

        for mask in range(1 << k):
            ones_count = bin(mask).count("1")
            if (ones_count % 2) != target_parity:
                forbidden_clause = [
                    -vars_k[bit] if ((mask >> bit) & 1) else vars_k[bit]
                    for bit in range(k)
                ]
                clauses.append(forbidden_clause)

    return clauses


def verify_assignment(clauses, assignment):
    for clause in clauses:
        if not any(
            assignment[abs(literal)] if literal > 0 else not assignment[abs(literal)]
            for literal in clause
        ):
            return False
    return True


def benchmark_heuristic(num_variables, clauses, strategy, repetitions=2):
    if strategy not in HEURISTICS:
        raise ValueError(f"Unknown heuristic: {strategy}")
    validate_integer(repetitions, "repetitions", 1)

    runtimes = []
    results = []

    for _ in range(repetitions):
        solver = CDCLSolver(
            num_variables=num_variables,
            clauses=clauses,
            strategy=strategy,
            propagation="watched",
        )
        start_time = time.perf_counter()
        result = solver.solve()
        elapsed_time = time.perf_counter() - start_time

        runtimes.append(elapsed_time)
        results.append(result)

    statuses = {result["status"] for result in results}
    if len(statuses) != 1:
        raise RuntimeError(f"Heuristic {strategy} produced inconsistent results")

    median_result = {
        key: statistics.median(result[key] for result in results)
        for key in STATISTIC_KEYS
    }
    median_result["status"] = results[0]["status"]
    median_result["runtime_seconds"] = statistics.median(runtimes)
    return median_result


def heuristic_work_score(result):
    return (
        result["conflicts"],
        result["decisions"],
        result["propagations"],
    )


def evaluate_cnf_instance(
    num_variables,
    clauses,
    repetitions=2,
    instance_type="variable_ksat",
):
    features = extract_cnf_features(num_variables, clauses)
    row = features.copy()
    row["instance_type"] = instance_type

    heuristic_results = {}
    for strategy in HEURISTICS:
        result = benchmark_heuristic(num_variables, clauses, strategy, repetitions)
        heuristic_results[strategy] = result
        row[f"{strategy}_runtime_seconds"] = result["runtime_seconds"]
        for key in STATISTIC_KEYS:
            row[f"{strategy}_{key}"] = result[key]
        row[f"{strategy}_status"] = result["status"]

    statuses = {result["status"] for result in heuristic_results.values()}
    if len(statuses) != 1:
        raise RuntimeError("Different heuristics produced inconsistent SAT results")

    best_heuristic = min(
        HEURISTICS,
        key=lambda strategy: (
            *heuristic_work_score(heuristic_results[strategy]),
            heuristic_results[strategy]["runtime_seconds"],
            HEURISTICS.index(strategy),
        ),
    )

    row["sat_status"] = next(iter(statuses))
    row["best_heuristic"] = best_heuristic
    return row


def _build_instance_plan(num_instances, rng):
    """Create diverse variable-clause-length regimes across SAT and UNSAT."""
    plan = []
    regimes = [
        "variable_length_ksat",
        "phase_transition_varied",
        "underconstrained_varied",
        "overconstrained_varied",
        "planted_sat_varied",
        "graph_coloring",
        "variable_xor_sat",
        "skewed_polarity_varied",
    ]

    for idx in range(num_instances):
        regime = regimes[idx % len(regimes)]

        if regime == "variable_length_ksat":
            n_vars = rng.randint(18, 42)
            ratio = rng.uniform(2.2, 5.2)
            n_clauses = max(1, round(n_vars * ratio))
            min_len = rng.randint(1, 3)
            max_len = rng.randint(max(min_len + 1, 4), min(7, n_vars))
            clauses = generate_random_cnf(
                n_vars, n_clauses, rng, min_clause_length=min_len, max_clause_length=max_len
            )
        elif regime == "phase_transition_varied":
            n_vars = rng.randint(18, 36)
            ratio = rng.uniform(3.7, 4.7)
            n_clauses = max(1, round(n_vars * ratio))
            min_len = rng.randint(2, 3)
            max_len = rng.randint(3, min(5, n_vars))
            clauses = generate_random_cnf(
                n_vars, n_clauses, rng, min_clause_length=min_len, max_clause_length=max_len
            )
        elif regime == "underconstrained_varied":
            n_vars = rng.randint(20, 45)
            ratio = rng.uniform(1.5, 3.2)
            n_clauses = max(1, round(n_vars * ratio))
            min_len = rng.randint(1, 3)
            max_len = rng.randint(4, min(7, n_vars))
            clauses = generate_random_cnf(
                n_vars, n_clauses, rng, min_clause_length=min_len, max_clause_length=max_len
            )
        elif regime == "overconstrained_varied":
            n_vars = rng.randint(15, 30)
            ratio = rng.uniform(4.8, 6.8)
            n_clauses = max(1, round(n_vars * ratio))
            min_len = rng.randint(2, 4)
            max_len = rng.randint(max(min_len, 4), min(6, n_vars))
            clauses = generate_random_cnf(
                n_vars, n_clauses, rng, min_clause_length=min_len, max_clause_length=max_len
            )
        elif regime == "planted_sat_varied":
            n_vars = rng.randint(20, 44)
            ratio = rng.uniform(2.0, 5.4)
            n_clauses = max(1, round(n_vars * ratio))
            min_len = rng.randint(1, 3)
            max_len = rng.randint(4, min(7, n_vars))
            clauses, hidden = generate_planted_sat_cnf(
                n_vars, n_clauses, rng, min_clause_length=min_len, max_clause_length=max_len
            )
            if not verify_assignment(clauses, hidden):
                raise RuntimeError("Planted assignment verification failed")
        elif regime == "graph_coloring":
            n_vertices = rng.randint(5, 9)
            n_colors = rng.choice([3, 4, 5])
            n_vars, clauses = generate_graph_coloring_cnf(n_vertices, n_colors, rng)
        elif regime == "variable_xor_sat":
            n_vars = rng.randint(12, 24)
            n_bg = rng.randint(n_vars, n_vars * 4)
            n_xor = rng.randint(1, 4)
            clauses = generate_variable_xor_cnf(n_vars, n_bg, n_xor, rng)
        else:  # skewed_polarity_varied
            n_vars = rng.randint(18, 38)
            ratio = rng.uniform(2.5, 5.0)
            n_clauses = max(1, round(n_vars * ratio))
            min_len = rng.randint(1, 3)
            max_len = rng.randint(3, min(6, n_vars))
            pos_prob = rng.choice([0.2, 0.3, 0.7, 0.8])
            clauses = generate_random_cnf(
                n_vars,
                n_clauses,
                rng,
                min_clause_length=min_len,
                max_clause_length=max_len,
                pos_prob=pos_prob,
            )

        plan.append((regime, n_vars, clauses))

    return plan


def _eval_worker(args):
    idx, instance_type, num_variables, clauses, repetitions = args
    row = evaluate_cnf_instance(
        num_variables=num_variables,
        clauses=clauses,
        repetitions=repetitions,
        instance_type=instance_type,
    )
    row["instance_id"] = idx
    return row


def generate_dataset(
    num_instances=480,
    repetitions=2,
    seed=42,
    output_path=DEFAULT_OUTPUT_PATH,
    workers=None,
):
    validate_integer(num_instances, "num_instances", 1)
    validate_integer(repetitions, "repetitions", 1)
    if seed is not None:
        validate_integer(seed, "seed", 0)

    if workers is None:
        workers = min(8, max(1, (os.cpu_count() or 2) - 1))
    validate_integer(workers, "workers", 1)

    rng = random.Random(seed)
    plan = _build_instance_plan(num_instances, rng)
    tasks = [
        (idx, inst_type, n_vars, clauses, repetitions)
        for idx, (inst_type, n_vars, clauses) in enumerate(plan, start=1)
    ]

    dataset = []
    if workers > 1 and num_instances >= 16:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for row in executor.map(_eval_worker, tasks, chunksize=4):
                dataset.append(row)
                if len(dataset) % 40 == 0 or len(dataset) == num_instances:
                    print(f"Completed {len(dataset)}/{num_instances} instances...")
        dataset.sort(key=lambda r: r["instance_id"])
    else:
        for task in tasks:
            row = _eval_worker(task)
            dataset.append(row)
            if len(dataset) % 40 == 0 or len(dataset) == num_instances:
                print(f"Completed {len(dataset)}/{num_instances} instances...")

    fieldnames = [
        "instance_id",
        *[k for k in dataset[0] if k not in ("instance_id", "best_heuristic")],
        "best_heuristic",
    ]

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with output_file.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(dataset)

    print("\n====================================")
    print("DATASET GENERATION COMPLETED")
    print("====================================")
    print("Total instances:", len(dataset))
    print("Output file:", output_file)

    print("\nSAT/UNSAT distribution:")
    for name, count in Counter(row["sat_status"] for row in dataset).items():
        print(f"  {name}: {count}")

    print("\nInstance regime distribution:")
    for name, count in Counter(row["instance_type"] for row in dataset).items():
        print(f"  {name}: {count}")

    print("\nBest heuristic distribution:")
    counts = Counter(row["best_heuristic"] for row in dataset)
    for strategy in HEURISTICS:
        print(f"  {strategy}: {counts[strategy]}")
    print("====================================")

    return dataset


def main():
    parser = argparse.ArgumentParser(description="Generate CNF heuristic benchmark dataset")
    parser.add_argument("--num-instances", type=int, default=480)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()

    generate_dataset(
        num_instances=args.num_instances,
        repetitions=args.repetitions,
        seed=args.seed,
        output_path=args.output,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
    