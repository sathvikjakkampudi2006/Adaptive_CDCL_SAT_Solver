import random
from itertools import product

from solver.cdcl import CDCLSolver


# Brute-force SAT checker used as an independent reference
def brute_force_sat(num_variables, clauses):
    for values in product([False, True], repeat=num_variables):
        satisfies_all = True

        for clause in clauses:
            clause_satisfied = any(
                values[abs(literal) - 1] == (literal > 0)
                for literal in clause
            )

            if not clause_satisfied:
                satisfies_all = False
                break

        if satisfies_all:
            return True

    return False


# Check that a returned SAT model really satisfies the formula
def validate_model(clauses, model):
    for clause in clauses:
        assert any(
            model[abs(literal)] == (literal > 0)
            for literal in clause
        ), f"Unsatisfied clause: {clause}"


def test_empty_formula():
    solver = CDCLSolver(3, [])
    result = solver.solve()

    assert result["status"] == "SAT"
    validate_model([], result["model"])

    print("Empty formula test passed!")


def test_empty_clause():
    solver = CDCLSolver(2, [[1, 2], []])
    result = solver.solve()

    assert result["status"] == "UNSAT"

    print("Empty clause test passed!")


def test_unsat_requiring_decisions():
    clauses = [
        [1, 2],
        [1, -2],
        [-1, 2],
        [-1, -2]
    ]

    solver = CDCLSolver(2, clauses)
    result = solver.solve()

    assert result["status"] == "UNSAT"
    assert result["decisions"] >= 1
    assert result["conflicts"] >= 1

    print("Decision-dependent UNSAT test passed!")


def test_sat_with_conflict_learning():
    clauses = [
        [-2, 3, -1],
        [-2, -3, -1]
    ]

    solver = CDCLSolver(3, clauses)
    result = solver.solve()

    assert result["status"] == "SAT"
    assert result["conflicts"] >= 1
    assert result["learned_clauses"] >= 1

    validate_model(clauses, result["model"])

    print("SAT with conflict learning test passed!")


def test_random_formulas():
    random.seed(42)

    total_tests = 150

    for test_number in range(total_tests):
        num_variables = random.randint(1, 5)
        num_clauses = random.randint(0, 10)

        clauses = []

        for _ in range(num_clauses):
            clause_length = random.randint(
                1, min(3, num_variables)
            )

            clause = []

            for _ in range(clause_length):
                variable = random.randint(1, num_variables)
                sign = random.choice([-1, 1])

                clause.append(sign * variable)

            clauses.append(clause)

        expected = brute_force_sat(num_variables, clauses)

        solver = CDCLSolver(num_variables, clauses)
        result = solver.solve()

        actual = result["status"] == "SAT"

        assert actual == expected, (
            f"\nMismatch in random test {test_number}"
            f"\nVariables: {num_variables}"
            f"\nClauses: {clauses}"
            f"\nExpected: {'SAT' if expected else 'UNSAT'}"
            f"\nActual: {result['status']}"
        )

        if actual:
            validate_model(clauses, result["model"])

    print(f"All {total_tests} random formula tests passed!")


if __name__ == "__main__":
    test_empty_formula()
    test_empty_clause()
    test_unsat_requiring_decisions()
    test_sat_with_conflict_learning()
    test_random_formulas()
    