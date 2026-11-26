from solver.cdcl import CDCLSolver


def test_sat_formula():

    # (x1 OR x2) AND (NOT x1 OR x2)

    clauses = [
        [1, 2],
        [-1, 2]
    ]

    solver = CDCLSolver(2, clauses)

    result = solver.solve()

    assert result["status"] == "SAT"

    # Verify that the returned model satisfies every clause
    for clause in clauses:

        assert any(
            result["model"][abs(literal)] == (literal > 0)
            for literal in clause
        )

    print("\nSAT Test Passed!")


def test_unsat_formula():

    # (x1) AND (NOT x1)

    clauses = [
        [1],
        [-1]
    ]

    solver = CDCLSolver(1, clauses)

    result = solver.solve()

    assert result["status"] == "UNSAT"

    print("\nUNSAT Test Passed!")


def test_conflict_learning():

    # A formula that produces a conflict
    # and requires clause learning.

    clauses = [
        [-2, 3, -1],
        [-2, -3, -1]
    ]

    solver = CDCLSolver(3, clauses)

    result = solver.solve()

    assert result["status"] == "SAT"

    assert result["conflicts"] >= 1

    assert result["learned_clauses"] >= 1

    print("\nConflict Learning Integration Test Passed!")


if __name__ == "__main__":

    test_sat_formula()

    test_unsat_formula()

    test_conflict_learning()
    