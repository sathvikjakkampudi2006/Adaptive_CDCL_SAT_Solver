class ConflictAnalyzer:
    """
    Implements First Unique Implication Point (1-UIP)
    conflict analysis for a CDCL SAT solver.
    """

    def analyze(self, clauses, conflict_index, assignment):

        if conflict_index < 0 or conflict_index >= len(clauses):
            raise ValueError("Invalid conflict clause index")

        current_level = assignment.current_level

        if current_level == 0:
            return None, 0

        seen = [False] * (assignment.num_variables + 1)

        learned_clause = [0]

        path_count = 0

        clause = clauses[conflict_index]

        trail_index = len(assignment.trail) - 1

        pivot = None
        pivot_variable = 0

        while True:

            # Examine literals in the current clause
            for literal in clause:

                variable = abs(literal)

                # Skip the pivot used in the previous resolution
                if variable == pivot_variable:
                    continue

                if seen[variable]:
                    continue

                level = assignment.levels[variable]

                if level == 0:
                    continue

                seen[variable] = True

                if level == current_level:
                    path_count += 1
                else:
                    learned_clause.append(literal)

            # Find the latest assigned variable in the trail
            while trail_index >= 0:

                candidate = assignment.trail[trail_index]

                if seen[abs(candidate)]:
                    pivot = candidate
                    break

                trail_index -= 1

            if pivot is None:
                raise RuntimeError(
                    "Unable to find UIP during conflict analysis"
                )

            pivot_variable = abs(pivot)

            seen[pivot_variable] = False

            path_count -= 1

            # First UIP reached
            if path_count == 0:

                learned_clause[0] = -pivot
                break

            # Obtain the reason for the pivot assignment
            reason_index = assignment.reasons[pivot_variable]

            if reason_index is None:
                raise RuntimeError(
                    "Encountered a decision before reaching the first UIP"
                )

            if reason_index < 0 or reason_index >= len(clauses):
                raise ValueError("Invalid reason clause index")

            clause = clauses[reason_index]

            trail_index -= 1

        # Remove duplicate literals
        unique_clause = []
        used = set()

        for literal in learned_clause:

            if literal not in used:
                unique_clause.append(literal)
                used.add(literal)

        learned_clause = unique_clause

        # Calculate backtracking level
        backtrack_level = 0

        for literal in learned_clause[1:]:

            variable = abs(literal)

            backtrack_level = max(
                backtrack_level,
                assignment.levels[variable]
            )

        return learned_clause, backtrack_level
    