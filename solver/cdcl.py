from solver.assignment import Assignment
from solver.propagation import UnitPropagator
from solver.conflict_analysis import ConflictAnalyzer
from solver.clause_learning import ClauseLearner
from solver.decision import DecisionMaker


class CDCLSolver:
    """
    Conflict-Driven Clause Learning SAT Solver.
    """

    def __init__(self, num_variables, clauses):

        self.num_variables = num_variables

        # Maintain an independent clause database
        self.clauses = [clause.copy() for clause in clauses]

        self.assignment = Assignment(num_variables)

        self.propagator = UnitPropagator()

        self.analyzer = ConflictAnalyzer()

        self.learner = ClauseLearner()

        self.decision_maker = DecisionMaker()

        # Solver statistics
        self.decisions = 0
        self.conflicts = 0
        self.learned_clauses = 0
        self.backtracks = 0

    def solve(self):

        while True:

            # Step 1: Unit propagation
            conflict = self.propagator.propagate(
                self.clauses,
                self.assignment
            )

            # Step 2: Handle conflict
            if conflict is not None:

                self.conflicts += 1

                # Conflict at decision level 0 means UNSAT
                if self.assignment.current_level == 0:

                    return self.result("UNSAT")

                # Step 3: Conflict analysis
                learned_clause, backtrack_level = self.analyzer.analyze(
                    self.clauses,
                    conflict,
                    self.assignment
                )

                # Step 4: Learn clause and backtrack
                self.learner.learn(
                    self.clauses,
                    learned_clause,
                    backtrack_level,
                    self.assignment
                )

                self.learned_clauses += 1
                self.backtracks += 1

                continue

            # Step 5: Select the next decision
            literal = self.decision_maker.choose_literal(
                self.clauses,
                self.assignment
            )

            # All variables assigned: SAT
            if literal is None:

                return self.result("SAT")

            # Step 6: Make a new decision
            self.assignment.new_decision_level()

            self.assignment.enqueue(literal)

            self.decisions += 1

    def result(self, status):

        model = {}

        if status == "SAT":

            for variable in range(1, self.num_variables + 1):

                model[variable] = (
                    self.assignment.values[variable] == 1
                )

        return {
            "status": status,
            "model": model,
            "decisions": self.decisions,
            "conflicts": self.conflicts,
            "propagations": self.propagator.propagation_count,
            "learned_clauses": self.learned_clauses,
            "backtracks": self.backtracks
        }
    