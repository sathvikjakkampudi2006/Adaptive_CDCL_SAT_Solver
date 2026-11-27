class BranchingHeuristics:
    """
    Branching strategies for the CDCL SAT solver:
    1. First Unassigned
    2. DLIS
    3. Jeroslow-Wang
    4. VSIDS with phase saving
    """

    def __init__(self, num_variables=None, decay=0.95):

        if not 0 < decay < 1:
            raise ValueError("Decay must be between 0 and 1")

        self.num_variables = num_variables
        self.decay = decay
        self.activity_increment = 1.0

        self.activity = (
            [0.0] * (num_variables + 1)
            if num_variables is not None else []
        )

        # +1 = True, -1 = False
        self.saved_phases = (
            [1] * (num_variables + 1)
            if num_variables is not None else []
        )

    def _ensure_size(self, num_variables):

        if self.num_variables is None:

            self.num_variables = num_variables
            self.activity = [0.0] * (num_variables + 1)
            self.saved_phases = [1] * (num_variables + 1)

        elif self.num_variables != num_variables:

            raise ValueError(
                "Heuristic variable count does not match assignment"
            )

    def choose_literal(self, clauses, assignment, strategy="first"):

        self._ensure_size(assignment.num_variables)

        if strategy == "first":
            return self.first_unassigned(assignment)

        elif strategy == "dlis":
            return self.dlis(clauses, assignment)

        elif strategy == "jeroslow_wang":
            return self.jeroslow_wang(clauses, assignment)

        elif strategy == "vsids":
            return self.vsids(assignment)

        else:
            raise ValueError(f"Unknown heuristic: {strategy}")

    # --------------------------------------------------
    # FIRST UNASSIGNED
    # --------------------------------------------------

    def first_unassigned(self, assignment):

        for variable in range(1, assignment.num_variables + 1):

            if assignment.values[variable] == 0:
                return variable

        return None

    # --------------------------------------------------
    # DLIS
    # --------------------------------------------------

    def dlis(self, clauses, assignment):

        n = assignment.num_variables

        positive_scores = [0] * (n + 1)
        negative_scores = [0] * (n + 1)

        for clause in clauses:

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

            if positive_scores[variable] > best_score:
                best_score = positive_scores[variable]
                best_literal = variable

            if negative_scores[variable] > best_score:
                best_score = negative_scores[variable]
                best_literal = -variable

        return best_literal

    # --------------------------------------------------
    # JEROSLOW-WANG
    # --------------------------------------------------

    def jeroslow_wang(self, clauses, assignment):

        n = assignment.num_variables

        scores = {
            literal: 0.0
            for variable in range(1, n + 1)
            for literal in (variable, -variable)
        }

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

    # --------------------------------------------------
    # VSIDS
    # --------------------------------------------------

    def vsids(self, assignment):

        best_variable = None
        best_activity = float("-inf")

        # Select the unassigned variable with maximum activity.
        # Ties are resolved by selecting the lowest variable index.
        for variable in range(1, assignment.num_variables + 1):

            if assignment.values[variable] != 0:
                continue

            if self.activity[variable] > best_activity:

                best_activity = self.activity[variable]
                best_variable = variable

        if best_variable is None:
            return None

        # Apply saved polarity.
        return best_variable * self.saved_phases[best_variable]

    # --------------------------------------------------
    # CONFLICT UPDATE AND PHASE SAVING
    # --------------------------------------------------

    def on_conflict(self, learned_clause, assignment):

        self._ensure_size(assignment.num_variables)

        # Save the phases of assigned variables before backtracking.
        for literal in assignment.trail:

            variable = abs(literal)

            self.saved_phases[variable] = (
                1 if literal > 0 else -1
            )

        # Increase activity of variables in the learned clause.
        for literal in learned_clause:

            variable = abs(literal)

            self.activity[variable] += self.activity_increment

        # Increase the relative importance of future activity bumps.
        self.activity_increment /= self.decay

        # Rescale to avoid numerical overflow.
        if self.activity_increment > 1e100:

            self.activity = [
                score / 1e100
                for score in self.activity
            ]

            self.activity_increment /= 1e100
            