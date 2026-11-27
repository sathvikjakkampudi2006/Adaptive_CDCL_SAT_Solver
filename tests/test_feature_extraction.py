import math
import pytest

from features.feature_extraction import extract_cnf_features


def test_basic_formula_features():

    clauses = [
        [1, -2],
        [2],
        [-1, 3, 3],
        []
    ]

    features = extract_cnf_features(4, clauses)

    assert features["num_variables"] == 4
    assert features["num_clauses"] == 4
    assert features["total_literal_occurrences"] == 6
    assert features["clause_variable_ratio"] == 1.0


def test_clause_length_features():

    clauses = [
        [1, -2],
        [2],
        [-1, 3, 3],
        []
    ]

    features = extract_cnf_features(4, clauses)

    assert features["average_clause_length"] == 1.5
    assert features["median_clause_length"] == 1.5
    assert features["minimum_clause_length"] == 0
    assert features["maximum_clause_length"] == 3

    assert math.isclose(
        features["clause_length_std"],
        math.sqrt(1.25)
    )


def test_clause_type_distribution():

    clauses = [
        [1],
        [-1, 2],
        [1, 2, 3],
        []
    ]

    features = extract_cnf_features(3, clauses)

    assert features["unit_clauses"] == 1
    assert features["binary_clauses"] == 1
    assert features["empty_clauses"] == 1

    assert features["unit_clause_ratio"] == 0.25
    assert features["binary_clause_ratio"] == 0.25
    assert features["empty_clause_ratio"] == 0.25


def test_literal_distribution():

    clauses = [
        [1, -2, 3],
        [-1, 2]
    ]

    features = extract_cnf_features(3, clauses)

    assert features["positive_literals"] == 3
    assert features["negative_literals"] == 2

    assert features["positive_literal_ratio"] == 0.6
    assert features["negative_literal_ratio"] == 0.4


def test_variable_occurrence_statistics():

    clauses = [
        [1, -2],
        [2],
        [-1, 3, 3]
    ]

    features = extract_cnf_features(4, clauses)

    assert features["appearing_variables"] == 3
    assert features["zero_occurrence_variables"] == 1

    assert features["minimum_variable_occurrences"] == 0
    assert features["maximum_variable_occurrences"] == 2

    assert features["average_variable_occurrences"] == 1.5

    assert math.isclose(
        features["variable_occurrence_std"],
        math.sqrt(0.75)
    )


def test_empty_formula():

    features = extract_cnf_features(3, [])

    assert features["num_variables"] == 3
    assert features["num_clauses"] == 0
    assert features["total_literal_occurrences"] == 0

    assert features["average_clause_length"] == 0.0
    assert features["unit_clause_ratio"] == 0.0
    assert features["binary_clause_ratio"] == 0.0

    assert features["positive_literal_ratio"] == 0.0
    assert features["negative_literal_ratio"] == 0.0


def test_formula_with_zero_variables():

    features = extract_cnf_features(0, [])

    assert features["num_variables"] == 0
    assert features["num_clauses"] == 0
    assert features["clause_variable_ratio"] == 0.0

    assert features["average_variable_occurrences"] == 0.0


def test_generator_input():

    clauses = (
        clause for clause in [[1, -2], [2], [-1, 3]]
    )

    features = extract_cnf_features(3, clauses)

    assert features["num_clauses"] == 3
    assert features["total_literal_occurrences"] == 5


def test_invalid_variable_count():

    with pytest.raises(ValueError):
        extract_cnf_features(-1, [[1]])

    with pytest.raises(TypeError):
        extract_cnf_features(2.5, [[1]])


def test_invalid_literals():

    with pytest.raises(ValueError):
        extract_cnf_features(2, [[0]])

    with pytest.raises(ValueError):
        extract_cnf_features(2, [[3]])

    with pytest.raises(TypeError):
        extract_cnf_features(2, [[1.5]])
        