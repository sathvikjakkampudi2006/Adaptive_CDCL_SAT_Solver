from solver.assignment import Assignment
from solver.conflict_analysis import ConflictAnalyzer


def test_first_uip():

    # CNF:
    #
    # C0: (NOT x2 OR x3 OR NOT x1)
    # C1: (NOT x2 OR NOT x3 OR NOT x1)

    clauses = [
        [-2, 3, -1],
        [-2, -3, -1]
    ]

    assignment = Assignment(3)

    # Decision Level 1
    assignment.new_decision_level()

    assert assignment.enqueue(1)

    # Decision Level 2
    assignment.new_decision_level()

    assert assignment.enqueue(2)

    # C0 implies x3 = True
    assert assignment.enqueue(
        3,
        reason=0
    )

    # Perform conflict analysis
    analyzer = ConflictAnalyzer()

    learned_clause, backtrack_level = analyzer.analyze(
        clauses,
        conflict_index=1,
        assignment=assignment
    )

    print("\n========== 1-UIP ANALYSIS ==========")

    print("Original Conflict Clause:", clauses[1])

    print("Learned Clause:", learned_clause)

    print("Backtrack Level:", backtrack_level)

    # Expected learned clause
    assert learned_clause == [-2, -1]

    # Expected backtracking level
    assert backtrack_level == 1

    print("\n1-UIP Test Passed!")


if __name__ == "__main__":
    test_first_uip()
    