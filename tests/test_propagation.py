from solver.assignment import Assignment
from solver.propagation import UnitPropagator


def test_unit_propagation():

    # Formula:
    #
    # (x1 OR x2)
    # AND (NOT x1)
    # AND (NOT x2 OR x3)

    clauses = [
        [1, 2],
        [-1],
        [-2, 3]
    ]

    assignment = Assignment(3)

    propagator = UnitPropagator()

    conflict = propagator.propagate(
        clauses,
        assignment
    )

    # No conflict should occur
    assert conflict is None

    # Check propagated assignments
    assert assignment.value(-1) == 1
    assert assignment.value(2) == 1
    assert assignment.value(3) == 1

    # Check propagation count
    assert propagator.propagation_count == 3

    # Check reasons
    assert assignment.reasons[1] == 1
    assert assignment.reasons[2] == 0
    assert assignment.reasons[3] == 2

    print("\n========== UNIT PROPAGATION ==========")

    assignment.display()

    print("\nTotal Propagations:",
          propagator.propagation_count)

    print("\nUnit Propagation Test Passed!")


def test_conflict_detection():

    # Formula:
    #
    # (x1) AND (NOT x1)

    clauses = [
        [1],
        [-1]
    ]

    assignment = Assignment(1)

    propagator = UnitPropagator()

    conflict = propagator.propagate(
        clauses,
        assignment
    )

    # Clause 1 should produce a conflict
    assert conflict == 1

    print("\nConflict detected successfully!")

    print("Conflicting Clause Index:", conflict)


if __name__ == "__main__":

    test_unit_propagation()

    test_conflict_detection()
    