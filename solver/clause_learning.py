class ClauseLearner:
    """
    Handles learned clause addition and
    non-chronological backtracking.
    """

    def learn(
        self,
        clauses,
        learned_clause,
        backtrack_level,
        assignment
    ):

        if not learned_clause:
            raise ValueError("Learned clause cannot be empty")

        if backtrack_level < 0:
            raise ValueError("Invalid backtracking level")

        if backtrack_level > assignment.current_level:
            raise ValueError("Backtracking level exceeds current level")

        # Step 1: Add learned clause to the CNF formula
        learned_index = len(clauses)

        clauses.append(learned_clause.copy())

        # Step 2: Backtrack to the calculated decision level
        assignment.backtrack(backtrack_level)

        # Step 3: Identify the asserting literal
        asserting_literal = learned_clause[0]

        # Step 4: Verify that all remaining literals are False
        for literal in learned_clause[1:]:

            if assignment.value(literal) != -1:

                raise RuntimeError(
                    "Learned clause is not unit after backtracking"
                )

        # Step 5: Propagate the asserting literal
        success = assignment.enqueue(
            asserting_literal,
            reason=learned_index
        )

        if not success:

            raise RuntimeError(
                "Failed to enqueue asserting literal"
            )

        return learned_index
    