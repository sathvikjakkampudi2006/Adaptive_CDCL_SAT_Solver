import csv
import random

import pytest

from ml.dataset_generation import (
    HEURISTICS,
    generate_random_cnf,
    generate_planted_sat_cnf,
    verify_assignment,
    benchmark_heuristic,
    evaluate_cnf_instance,
    generate_dataset
)


# --------------------------------------------------
# RANDOM CNF GENERATION TESTS
# --------------------------------------------------

def test_random_cnf_generation():

    clauses = generate_random_cnf(
        num_variables=5,
        num_clauses=10,
        rng=random.Random(42)
    )

    assert len(clauses) == 10

    for clause in clauses:

        assert 1 <= len(clause) <= 4

        for literal in clause:
            assert 1 <= abs(literal) <= 5


def test_random_cnf_reproducibility():

    clauses1 = generate_random_cnf(
        5,
        10,
        rng=random.Random(42)
    )

    clauses2 = generate_random_cnf(
        5,
        10,
        rng=random.Random(42)
    )

    assert clauses1 == clauses2


def test_random_cnf_invalid_input():

    with pytest.raises(ValueError):
        generate_random_cnf(0, 10)

    with pytest.raises(ValueError):
        generate_random_cnf(5, -1)

    with pytest.raises(ValueError):
        generate_random_cnf(
            3,
            5,
            min_clause_length=4,
            max_clause_length=5
        )

    with pytest.raises(TypeError):
        generate_random_cnf(True, 5)


def test_variable_clause_lengths():

    clauses = generate_random_cnf(
        num_variables=6,
        num_clauses=50,
        rng=random.Random(42),
        min_clause_length=1,
        max_clause_length=4
    )

    lengths = {
        len(clause)
        for clause in clauses
    }

    assert all(
        1 <= length <= 4
        for length in lengths
    )

    # Multiple clause lengths should be generated.
    assert len(lengths) > 1


# --------------------------------------------------
# PLANTED SAT GENERATION TESTS
# --------------------------------------------------

def test_planted_sat_generation():

    clauses, assignment = generate_planted_sat_cnf(
        num_variables=6,
        num_clauses=15,
        rng=random.Random(42)
    )

    assert len(clauses) == 15
    assert len(assignment) == 6

    assert verify_assignment(
        clauses,
        assignment
    )


def test_planted_sat_reproducibility():

    clauses1, assignment1 = generate_planted_sat_cnf(
        5,
        10,
        rng=random.Random(42)
    )

    clauses2, assignment2 = generate_planted_sat_cnf(
        5,
        10,
        rng=random.Random(42)
    )

    assert clauses1 == clauses2
    assert assignment1 == assignment2


def test_planted_sat_with_variable_clause_lengths():

    clauses, assignment = generate_planted_sat_cnf(
        num_variables=6,
        num_clauses=50,
        rng=random.Random(42),
        min_clause_length=1,
        max_clause_length=4
    )

    assert verify_assignment(
        clauses,
        assignment
    )

    assert all(
        1 <= len(clause) <= 4
        for clause in clauses
    )


# --------------------------------------------------
# HEURISTIC BENCHMARKING TESTS
# --------------------------------------------------

def test_benchmark_heuristic():

    clauses = [
        [1, 2],
        [-1, 3],
        [-2, -3]
    ]

    result = benchmark_heuristic(
        num_variables=3,
        clauses=clauses,
        strategy="vsids",
        repetitions=2
    )

    assert result["status"] == "SAT"

    assert result["runtime_seconds"] >= 0

    for key in [
        "decisions",
        "conflicts",
        "propagations",
        "learned_clauses",
        "backtracks"
    ]:
        assert key in result


def test_benchmark_invalid_heuristic():

    with pytest.raises(ValueError):

        benchmark_heuristic(
            num_variables=3,
            clauses=[[1, 2]],
            strategy="invalid"
        )


# --------------------------------------------------
# CNF INSTANCE EVALUATION TESTS
# --------------------------------------------------

def test_evaluate_cnf_instance():

    clauses = [
        [1, 2],
        [-1, 3],
        [-2, -3]
    ]

    row = evaluate_cnf_instance(
        num_variables=3,
        clauses=clauses,
        repetitions=1
    )

    assert row["num_variables"] == 3
    assert row["num_clauses"] == 3

    assert row["best_heuristic"] in HEURISTICS
    assert row["sat_status"] == "SAT"

    assert row["instance_type"] == "random_cnf"

    for strategy in HEURISTICS:

        assert f"{strategy}_runtime_seconds" in row
        assert f"{strategy}_decisions" in row
        assert f"{strategy}_conflicts" in row
        assert f"{strategy}_propagations" in row
        assert f"{strategy}_learned_clauses" in row
        assert f"{strategy}_backtracks" in row
        assert f"{strategy}_status" in row


# --------------------------------------------------
# DATASET GENERATION TESTS
# --------------------------------------------------

def test_dataset_generation_and_csv(tmp_path):

    output_file = tmp_path / "test_dataset.csv"

    dataset = generate_dataset(
        num_instances=4,
        min_variables=4,
        max_variables=5,
        min_clause_ratio=1.0,
        max_clause_ratio=1.5,
        min_clause_length=1,
        max_clause_length=4,
        repetitions=1,
        seed=42,
        output_path=output_file
    )

    assert len(dataset) == 4
    assert output_file.exists()

    with output_file.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        rows = list(csv.DictReader(csv_file))

    assert len(rows) == 4

    assert "best_heuristic" in rows[0]
    assert "num_variables" in rows[0]
    assert "num_clauses" in rows[0]
    assert "instance_type" in rows[0]
    assert "sat_status" in rows[0]

    for row in rows:

        assert row["best_heuristic"] in HEURISTICS

        assert row["instance_type"] in [
            "random_cnf",
            "planted_sat"
        ]

        assert row["sat_status"] in [
            "SAT",
            "UNSAT"
        ]

    # The generator alternates between random and planted instances.
    assert dataset[0]["instance_type"] == "random_cnf"
    assert dataset[1]["instance_type"] == "planted_sat"


def test_dataset_generation_invalid_input(tmp_path):

    with pytest.raises(ValueError):

        generate_dataset(
            num_instances=0,
            output_path=tmp_path / "invalid.csv"
        )

    with pytest.raises(ValueError):

        generate_dataset(
            min_variables=15,
            max_variables=5,
            output_path=tmp_path / "invalid.csv"
        )

    with pytest.raises(ValueError):

        generate_dataset(
            min_variables=4,
            max_variables=8,
            min_clause_length=5,
            output_path=tmp_path / "invalid.csv"
        )
        