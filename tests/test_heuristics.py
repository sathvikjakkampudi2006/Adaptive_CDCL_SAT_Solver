from solver.assignment import Assignment
from solver.heuristics import BranchingHeuristics


def test_first_unassigned():

    assignment = Assignment(3)
    assignment.enqueue(1)

    heuristic = BranchingHeuristics()

    literal = heuristic.choose_literal(
        [],
        assignment,
        "first"
    )

    assert literal == 2

    print("First Unassigned test passed!")


def test_dlis():

    clauses = [
        [1, 2],
        [1, -3],
        [1, 3]
    ]

    assignment = Assignment(3)

    heuristic = BranchingHeuristics()

    literal = heuristic.choose_literal(
        clauses,
        assignment,
        "dlis"
    )

    assert literal == 1

    print("DLIS test passed!")


def test_jw():

    clauses = [
        [1, 2],
        [1, -3],
        [1, 3]
    ]

    assignment = Assignment(3)

    heuristic = BranchingHeuristics()

    literal = heuristic.choose_literal(
        clauses,
        assignment,
        "jeroslow_wang"
    )

    assert literal == 1

    print("Jeroslow-Wang test passed!")


def test_heuristic_ignores_satisfied_clauses():

    clauses = [
        [1, 2],
        [-2, 3],
        [3, 4]
    ]

    assignment = Assignment(4)
    assignment.enqueue(1)

    heuristic = BranchingHeuristics()

    literal = heuristic.choose_literal(
        clauses,
        assignment,
        "dlis"
    )

    assert literal == 3

    print("Satisfied clause handling test passed!")


def test_all_variables_assigned():

    assignment = Assignment(2)
    assignment.enqueue(1)
    assignment.enqueue(-2)

    heuristic = BranchingHeuristics()

    for strategy in ["first", "dlis", "jeroslow_wang"]:

        literal = heuristic.choose_literal(
            [],
            assignment,
            strategy
        )

        assert literal is None

    print("All variables assigned test passed!")


if __name__ == "__main__":

    test_first_unassigned()
    test_dlis()
    test_jw()
    test_heuristic_ignores_satisfied_clauses()
    test_all_variables_assigned()
    