from solver.assignment import Assignment


def test_assignment():

    assignment = Assignment(3)

    # Level 0 assignment
    assert assignment.enqueue(1)

    # Start decision level 1
    assignment.new_decision_level()

    assert assignment.enqueue(-2)

    # Start decision level 2
    assignment.new_decision_level()

    assert assignment.enqueue(3)

    # Check assignments
    assert assignment.value(1) == 1
    assert assignment.value(2) == -1
    assert assignment.value(3) == 1

    assert assignment.current_level == 2

    print("\nBefore Backtracking:")
    assignment.display()

    # Backtrack to level 1
    assignment.backtrack(1)

    print("\nAfter Backtracking:")
    assignment.display()

    # Verify backtracking
    assert assignment.value(1) == 1
    assert assignment.value(-2) == 1
    assert assignment.value(3) == 0

    assert assignment.current_level == 1

    print("\nAll assignment tests passed!")


if __name__ == "__main__":
    test_assignment()
    