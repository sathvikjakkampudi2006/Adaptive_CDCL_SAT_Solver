class WatchedLiteralPropagator:
    """
    Genuine two-watched-literals unit propagator.

    Processes only clauses watching the literal that has
    just become false. It does not scan every clause.
    """

    def __init__(self):
        self.watchers = {}
        self.watch_positions = {}
        self.initialized_clause_count = 0
        self.qhead = 0
        self.propagation_count = 0

        # Detect when Assignment.backtrack() replaces the trail.
        self._trail_reference = None

    def _add_watcher(self, literal, clause_index):
        self.watchers.setdefault(literal, []).append(clause_index)

    def _initialize_clause(
        self,
        clause_index,
        clause,
        assignment,
        initial_database=False
    ):

        if not clause:
            return clause_index

        unique_literals = list(dict.fromkeys(clause))

        # A clause containing only repetitions of one literal
        # is logically a unit clause.
        if len(unique_literals) == 1:

            literal = unique_literals[0]

            self.watch_positions[clause_index] = (0, 0)
            self._add_watcher(literal, clause_index)

            value = assignment.value(literal)

            if value == -1:
                return clause_index

            if value == 0:
                if not assignment.enqueue(literal, reason=clause_index):
                    return clause_index

                self.propagation_count += 1

            return None

        # Preserve the first two distinct literal positions for
        # clauses in the original database.
        if initial_database:

            watch1 = 0

            watch2 = next(
                i for i in range(1, len(clause))
                if clause[i] != clause[watch1]
            )

        else:

            # For learned clauses, prefer non-false literals.
            candidates = [
                i for i, literal in enumerate(clause)
                if assignment.value(literal) != -1
            ]

            if len(candidates) >= 2:

                watch1, watch2 = candidates[:2]

            elif len(candidates) == 1:

                watch1 = candidates[0]

                watch2 = next(
                    i for i in range(len(clause))
                    if i != watch1
                    and clause[i] != clause[watch1]
                )

            else:
                return clause_index

        self.watch_positions[clause_index] = (watch1, watch2)

        self._add_watcher(clause[watch1], clause_index)
        self._add_watcher(clause[watch2], clause_index)

        # Original clauses are processed through their trail events.
        if initial_database:
            return None

        # Newly learned clauses must be checked immediately.
        values = [
            assignment.value(literal)
            for literal in clause
        ]

        if 1 in values:
            return None

        unassigned = [
            literal for literal in unique_literals
            if assignment.value(literal) == 0
        ]

        if not unassigned:
            return clause_index

        if len(unassigned) == 1:

            literal = unassigned[0]

            if not assignment.enqueue(literal, reason=clause_index):
                return clause_index

            self.propagation_count += 1

        return None

    def _initialize_new_clauses(self, clauses, assignment):

        initial_database = self.initialized_clause_count == 0

        while self.initialized_clause_count < len(clauses):

            clause_index = self.initialized_clause_count

            conflict = self._initialize_clause(
                clause_index,
                clauses[clause_index],
                assignment,
                initial_database
            )

            self.initialized_clause_count += 1

            if conflict is not None:
                return conflict

        return None

    def _process_assignment(self, assigned_literal, clauses, assignment):

        false_literal = -assigned_literal

        affected = self.watchers.get(false_literal, [])

        # Process this watch list without losing unprocessed entries.
        self.watchers[false_literal] = []

        for offset, clause_index in enumerate(affected):

            clause = clauses[clause_index]

            if len(clause) == 1:

                if assignment.value(clause[0]) == -1:
                    self.watchers[false_literal].extend(
                        affected[offset:]
                    )
                    return clause_index

                self.watchers[false_literal].append(clause_index)
                continue

            watch1, watch2 = self.watch_positions[clause_index]

            if clause[watch1] == false_literal:
                false_watch = watch1
                other_watch = watch2

            elif clause[watch2] == false_literal:
                false_watch = watch2
                other_watch = watch1

            else:
                continue

            other_literal = clause[other_watch]
            other_value = assignment.value(other_literal)

            # The other watched literal already satisfies the clause.
            if other_value == 1:
                self.watchers[false_literal].append(clause_index)
                continue

            replacement = None

            for position, literal in enumerate(clause):

                if position == false_watch or position == other_watch:
                    continue

                if literal == false_literal:
                    continue

                if assignment.value(literal) != -1:
                    replacement = position
                    break

            # Move the false watch if another suitable literal exists.
            if replacement is not None:

                new_literal = clause[replacement]

                if false_watch == watch1:
                    self.watch_positions[clause_index] = (
                        replacement,
                        watch2
                    )
                else:
                    self.watch_positions[clause_index] = (
                        watch1,
                        replacement
                    )

                self._add_watcher(new_literal, clause_index)
                continue

            # No replacement: retain the false watch.
            self.watchers[false_literal].append(clause_index)

            # Both watched literals are false.
            if other_value == -1:

                self.watchers[false_literal].extend(
                    affected[offset + 1:]
                )

                return clause_index

            # The other watched literal is unassigned: propagate it.
            if not assignment.enqueue(
                other_literal,
                reason=clause_index
            ):

                self.watchers[false_literal].extend(
                    affected[offset + 1:]
                )

                return clause_index

            self.propagation_count += 1

        return None

    def propagate(self, clauses, assignment):
        """
        Perform watched-literal unit propagation.

        Returns:
            None: no conflict
            int: index of conflicting clause
        """

        # IMPORTANT:
        # Assignment.backtrack() replaces assignment.trail with a
        # new list. Detect that replacement and rewind qhead.
        #
        # Checking only qhead > len(trail) is insufficient:
        # a new trail can have the same length as the old qhead.
        if self._trail_reference is not assignment.trail:

            self.qhead = 0
            self._trail_reference = assignment.trail

        conflict = self._initialize_new_clauses(
            clauses,
            assignment
        )

        if conflict is not None:
            return conflict

        while self.qhead < len(assignment.trail):

            assigned_literal = assignment.trail[self.qhead]
            self.qhead += 1

            conflict = self._process_assignment(
                assigned_literal,
                clauses,
                assignment
            )

            if conflict is not None:
                return conflict

        return None
    