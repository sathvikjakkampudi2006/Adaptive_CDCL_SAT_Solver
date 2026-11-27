class BranchingHeuristics:
    """
    Implements different branching strategies for CDCL.
    """

    def choose_literal(self, clauses, assignment, strategy="first"):

        if strategy == "first":
            return self.first_unassigned(assignment)

        elif strategy == "dlis":
            return self.dlis(clauses, assignment)

        elif strategy == "jeroslow_wang":
            return self.jeroslow_wang(clauses, assignment)

        else:
            raise ValueError(f"Unknown heuristic: {strategy}")

    def first_unassigned(self, assignment):

        for variable in range(1, assignment.num_variables + 1):

            if assignment.values[variable] == 0:
                return variable

        return None

    def dlis(self, clauses, assignment):

        n = assignment.num_variables

        positive_scores = [0] * (n + 1)
        negative_scores = [0] * (n + 1)

        for clause in clauses:

            # Ignore satisfied clauses
            if any(assignment.value(lit) == 1 for lit in clause):
                continue

            for literal in clause:

                if assignment.value(literal) == 0:

                    variable = abs(literal)

                    if literal > 0:
                        positive_scores[variable] += 1
                    else:
                        negative_scores[variable] += 1

        best_literal = None
        best_score = 0

        for variable in range(1, n + 1):

            if assignment.values[variable] != 0:
                continue

            # Positive polarity
            if positive_scores[variable] > best_score:
                best_score = positive_scores[variable]
                best_literal = variable

            # Negative polarity
            if negative_scores[variable] > best_score:
                best_score = negative_scores[variable]
                best_literal = -variable

        return best_literal

    def jeroslow_wang(self, clauses, assignment):

        n = assignment.num_variables

        scores = {}

        for variable in range(1, n + 1):
            scores[variable] = 0.0
            scores[-variable] = 0.0

        for clause in clauses:

            if any(assignment.value(lit) == 1 for lit in clause):
                continue

            weight = 2.0 ** (-len(clause))

            for literal in clause:

                if assignment.value(literal) == 0:
                    scores[literal] += weight

        best_literal = None
        best_score = 0.0

        for variable in range(1, n + 1):

            if assignment.values[variable] != 0:
                continue

            for literal in (variable, -variable):

                if scores[literal] > best_score:
                    best_score = scores[literal]
                    best_literal = literal

        return best_literal
    