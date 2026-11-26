from solver.assignment import Assignment
from solver.conflict_analysis import ConflictAnalyzer
from solver.clause_learning import ClauseLearner


def test_clause_learning_and_backtracking():

    # Original CNF:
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
    assert assignment.enqueue(3, reason=0)

    print("\n========== BEFORE CONFLICT ANALYSIS ==========")

    assignment.display()

    # Step 1: Analyze conflict
    analyzer = ConflictAnalyzer()

    learned_clause, backtrack_level = analyzer.analyze(
        clauses,
        conflict_index=1,
        assignment=assignment
    )

    print("\nLearned Clause:", learned_clause)

    print("Backtrack Level:", backtrack_level)

    # Step 2: Learn clause and backtrack
    learner = ClauseLearner()

    learned_index = learner.learn(
        clauses,
        learned_clause,
        backtrack_level,
        assignment
    )

    print("\n========== AFTER CLAUSE LEARNING ==========")

    print("Learned Clause Index:", learned_index)

    print("Updated CNF:", clauses)

    assignment.display()

    # Verify learned clause
    assert clauses[learned_index] == [-2, -1]

    # Verify backtracking
    assert assignment.current_level == 1

    # x1 should be preserved
    assert assignment.value(1) == 1

    # x2 should now be False
    assert assignment.value(2) == -1

    # x3 should be unassigned
    assert assignment.value(3) == 0

    # Verify reason for learned assignment
    assert assignment.reasons[2] == learned_index

    # Verify trail
    assert assignment.trail == [1, -2]

    print("\nClause Learning Test Passed!")


if __name__ == "__main__":
    test_clause_learning_and_backtracking()
    