import random
from itertools import product

from solver.assignment import Assignment
from solver.watched_propagation import WatchedLiteralPropagator
from solver.cdcl import CDCLSolver


def brute_force_sat(num_variables, clauses):

    for values in product([False, True], repeat=num_variables):

        if all(
            any(
                values[abs(literal) - 1] == (literal > 0)
                for literal in clause
            )
            for clause in clauses
        ):
            return True

    return False


def validate_model(clauses, model):

    for clause in clauses:

        assert any(
            model[abs(literal)] == (literal > 0)
            for literal in clause
        ), f"Unsatisfied clause: {clause}"


def test_watched_unit_propagation():

    clauses = [
        [1, 2],
        [-1],
        [-2, 3]
    ]

    assignment = Assignment(3)
    propagator = WatchedLiteralPropagator()

    conflict = propagator.propagate(clauses, assignment)

    assert conflict is None

    assert assignment.value(-1) == 1
    assert assignment.value(2) == 1
    assert assignment.value(3) == 1

    assert propagator.propagation_count == 3

    assert assignment.reasons[1] == 1
    assert assignment.reasons[2] == 0
    assert assignment.reasons[3] == 2


def test_watched_conflict_detection():

    clauses = [
        [1],
        [-1]
    ]

    assignment = Assignment(1)
    propagator = WatchedLiteralPropagator()

    conflict = propagator.propagate(clauses, assignment)

    assert conflict == 1


def test_watched_empty_clause():

    clauses = [
        [1, 2],
        []
    ]

    assignment = Assignment(2)
    propagator = WatchedLiteralPropagator()

    conflict = propagator.propagate(clauses, assignment)

    assert conflict == 1


def test_watched_clause_becomes_unit():

    clauses = [
        [1, 2, 3]
    ]

    assignment = Assignment(3)
    propagator = WatchedLiteralPropagator()

    assignment.new_decision_level()
    assignment.enqueue(-1)

    conflict = propagator.propagate(clauses, assignment)

    assert conflict is None

    # The watch on literal 1 should move to literal 3.
    assert assignment.value(2) == 0
    assert assignment.value(3) == 0

    # Assign the second literal false.
    assignment.new_decision_level()
    assignment.enqueue(-2)

    conflict = propagator.propagate(clauses, assignment)

    assert conflict is None
    assert assignment.value(3) == 1
    assert assignment.reasons[3] == 0


def test_watched_backtracking():

    clauses = [
        [1, 2, 3]
    ]

    assignment = Assignment(3)
    propagator = WatchedLiteralPropagator()

    assignment.new_decision_level()
    assignment.enqueue(-1)

    assert propagator.propagate(clauses, assignment) is None

    assignment.new_decision_level()
    assignment.enqueue(-2)

    assert propagator.propagate(clauses, assignment) is None
    assert assignment.value(3) == 1

    # Backtrack and make a different decision.
    assignment.backtrack(0)

    assert assignment.value(1) == 0
    assert assignment.value(2) == 0
    assert assignment.value(3) == 0

    assignment.new_decision_level()
    assignment.enqueue(-1)

    assert propagator.propagate(clauses, assignment) is None


def test_learned_clause_registration():

    clauses = [
        [1, 2, 3]
    ]

    assignment = Assignment(3)
    propagator = WatchedLiteralPropagator()

    assert propagator.propagate(clauses, assignment) is None

    # Simulate a clause learned during CDCL execution.
    learned_clause = [-1, 2]

    clauses.append(learned_clause)

    assignment.new_decision_level()
    assignment.enqueue(1)

    assert propagator.propagate(clauses, assignment) is None

    assert 1 in propagator.watch_positions
    assert propagator.initialized_clause_count == 2


def test_watched_cdcl_sat():

    clauses = [
        [1, 2],
        [-1, 3],
        [-2, 3]
    ]

    solver = CDCLSolver(
        3,
        clauses,
        propagation="watched"
    )

    result = solver.solve()

    assert result["status"] == "SAT"
    validate_model(clauses, result["model"])


def test_watched_cdcl_unsat():

    clauses = [
        [1, 2],
        [1, -2],
        [-1, 2],
        [-1, -2]
    ]

    solver = CDCLSolver(
        2,
        clauses,
        propagation="watched"
    )

    result = solver.solve()

    assert result["status"] == "UNSAT"


def test_watched_random_formulas():

    rng = random.Random(42)

    total_tests = 150

    for test_number in range(total_tests):

        num_variables = rng.randint(1, 5)
        num_clauses = rng.randint(0, 10)

        clauses = []

        for _ in range(num_clauses):

            clause_length = rng.randint(
                1,
                min(3, num_variables)
            )

            clause = []

            for _ in range(clause_length):

                variable = rng.randint(1, num_variables)
                sign = rng.choice([-1, 1])

                clause.append(sign * variable)

            clauses.append(clause)

        expected = brute_force_sat(num_variables, clauses)

        solver = CDCLSolver(
            num_variables,
            clauses,
            propagation="watched"
        )

        result = solver.solve()

        actual = result["status"] == "SAT"

        assert actual == expected, (
            f"Mismatch in random test {test_number}"
            f"\nVariables: {num_variables}"
            f"\nClauses: {clauses}"
            f"\nExpected: {expected}"
            f"\nActual: {result['status']}"
        )

        if actual:
            validate_model(clauses, result["model"])
            