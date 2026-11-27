from solver.heuristics import BranchingHeuristics


class DecisionMaker:

    def __init__(self, num_variables=None, strategy="first"):

        self.strategy = strategy
        self.heuristics = BranchingHeuristics(num_variables)

    def set_strategy(self, strategy):

        self.strategy = strategy

    def choose_literal(self, clauses, assignment):

        return self.heuristics.choose_literal(
            clauses,
            assignment,
            self.strategy
        )

    def on_conflict(self, learned_clause, assignment):

        self.heuristics.on_conflict(
            learned_clause,
            assignment
        )
        