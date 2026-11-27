import csv

import pytest

from ml.dataset_generation import (
    HEURISTICS,
    generate_random_cnf,
    benchmark_heuristic,
    evaluate_cnf_instance,
    generate_dataset
)


def test_random_cnf_generation():

    clauses = generate_random_cnf(
        num_variables=5,
        num_clauses=10,
        rng=__import__("random").Random(42)
    )

    assert len(clauses) == 10

    for clause in clauses:

        assert 1 <= len(clause) <= 4

        for literal in clause:
            assert 1 <= abs(literal) <= 5


def test_random_cnf_reproducibility():

    import random

    clauses1 = generate_random_cnf(
        5, 10, rng=random.Random(42)
    )

    clauses2 = generate_random_cnf(
        5, 10, rng=random.Random(42)
    )

    assert clauses1 == clauses2


def test_random_cnf_invalid_input():

    with pytest.raises(ValueError):
        generate_random_cnf(0, 10)

    with pytest.raises(ValueError):
        generate_random_cnf(5, -1)

    with pytest.raises(ValueError):
        generate_random_cnf(
            3, 5,
            min_clause_length=4,
            max_clause_length=5
        )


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

    assert "decisions" in result
    assert "conflicts" in result
    assert "propagations" in result
    assert "learned_clauses" in result
    assert "backtracks" in result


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

    for strategy in HEURISTICS:

        assert f"{strategy}_runtime_seconds" in row
        assert f"{strategy}_decisions" in row
        assert f"{strategy}_conflicts" in row
        assert f"{strategy}_propagations" in row


def test_dataset_generation_and_csv(tmp_path):

    output_file = tmp_path / "test_dataset.csv"

    dataset = generate_dataset(
        num_instances=2,
        min_variables=3,
        max_variables=4,
        min_clause_ratio=1.0,
        max_clause_ratio=1.5,
        repetitions=1,
        seed=42,
        output_path=output_file
    )

    assert len(dataset) == 2
    assert output_file.exists()

    with output_file.open(
        "r",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        rows = list(csv.DictReader(csv_file))

    assert len(rows) == 2

    assert "best_heuristic" in rows[0]
    assert "num_variables" in rows[0]
    assert "num_clauses" in rows[0]

    for row in rows:
        assert row["best_heuristic"] in HEURISTICS
        