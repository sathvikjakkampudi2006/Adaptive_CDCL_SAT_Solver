from solver.assignment import Assignment
from solver.heuristics import BranchingHeuristics
from solver.decision import DecisionMaker
from solver.cdcl import CDCLSolver


def test_first_unassigned():

    assignment = Assignment(4)
    heuristic = BranchingHeuristics(4)

    assert heuristic.choose_literal([], assignment, "first") == 1


def test_dlis():

    clauses = [[1, 2], [-2, 3], [3, 4]]

    assignment = Assignment(4)
    assignment.enqueue(1)

    heuristic = BranchingHeuristics(4)

    assert heuristic.choose_literal(clauses, assignment, "dlis") == 3


def test_jw():

    clauses = [[1, 2], [1], [-2, 3]]

    assignment = Assignment(3)
    heuristic = BranchingHeuristics(3)

    assert heuristic.choose_literal(
        clauses, assignment, "jeroslow_wang"
    ) == 1


def test_heuristic_ignores_satisfied_clauses():

    clauses = [[1, 2], [-1, 3]]

    assignment = Assignment(3)
    assignment.enqueue(1)

    heuristic = BranchingHeuristics(3)

    literal = heuristic.choose_literal(
        clauses, assignment, "dlis"
    )

    assert literal == 3


def test_all_variables_assigned():

    assignment = Assignment(2)
    assignment.enqueue(1)
    assignment.enqueue(-2)

    heuristic = BranchingHeuristics(2)

    assert heuristic.choose_literal([], assignment, "first") is None


def test_vsids_selects_highest_activity():

    assignment = Assignment(3)
    heuristic = BranchingHeuristics(3)

    heuristic.activity[1] = 2.0
    heuristic.activity[2] = 10.0
    heuristic.activity[3] = 5.0

    assert heuristic.choose_literal([], assignment, "vsids") == 2


def test_vsids_updates_activity():

    assignment = Assignment(3)
    heuristic = BranchingHeuristics(3)

    learned_clause = [1, -2]

    heuristic.on_conflict(learned_clause, assignment)

    assert heuristic.activity[1] > 0
    assert heuristic.activity[2] > 0
    assert heuristic.activity[3] == 0


def test_vsids_phase_saving():

    assignment = Assignment(3)
    heuristic = BranchingHeuristics(3)

    # Create a decision level before assigning variables.
    assignment.new_decision_level()

    # Assign x1=False and x2=True.
    assignment.enqueue(-1)
    assignment.enqueue(2)

    # Save phases and update activities.
    heuristic.on_conflict([-1, 2], assignment)

    assert heuristic.saved_phases[1] == -1
    assert heuristic.saved_phases[2] == 1

    # Make x1 the highest-activity variable.
    heuristic.activity[1] = 10.0
    heuristic.activity[2] = 5.0
    heuristic.activity[3] = 0.0

    # Backtrack to level 0.
    assignment.backtrack(0)

    # All variables should now be unassigned.
    assert assignment.values == [0, 0, 0, 0]

    # VSIDS should select x1 with its saved negative phase.
    literal = heuristic.choose_literal([], assignment, "vsids")

    assert literal == -1


def test_vsids_ignores_assigned_variables():

    assignment = Assignment(3)
    heuristic = BranchingHeuristics(3)

    assignment.enqueue(1)

    heuristic.activity[1] = 100.0
    heuristic.activity[2] = 5.0
    heuristic.activity[3] = 10.0

    assert heuristic.choose_literal([], assignment, "vsids") == 3


def test_cdcl_vsids_integration():

    clauses = [
        [1, 2],
        [-1, 2],
        [1, -2]
    ]

    solver = CDCLSolver(
        num_variables=2,
        clauses=clauses,
        strategy="vsids"
    )

    result = solver.solve()

    assert result["status"] == "SAT"
    