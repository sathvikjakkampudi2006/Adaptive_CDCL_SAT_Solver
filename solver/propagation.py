class UnitPropagator:
    """
    Implements basic Unit Propagation.

    Scans all clauses and identifies:
    1. Satisfied clauses
    2. Conflicting clauses
    3. Unit clauses requiring propagation
    """

    def __init__(self):
        self.propagation_count = 0

    def propagate(self, clauses, assignment):

        """
        Perform unit propagation until no more
        forced assignments can be made.

        Parameters:
            clauses: List of CNF clauses
            assignment: Assignment object

        Returns:
            None: No conflict
            int: Index of conflicting clause
        """

        while True:

            changed = False

            # Examine every clause
            for clause_index, clause in enumerate(clauses):

                unassigned_literals = []
                clause_satisfied = False

                # Evaluate each literal
                for literal in clause:

                    value = assignment.value(literal)

                    # At least one literal is True
                    if value == 1:
                        clause_satisfied = True
                        break

                    # Literal is unassigned
                    elif value == 0:
                        unassigned_literals.append(literal)

                # Clause is already satisfied
                if clause_satisfied:
                    continue

                # No unassigned literals and no True literals
                # Therefore, all literals are False
                if len(unassigned_literals) == 0:

                    return clause_index

                # Exactly one unassigned literal
                # Therefore, it must be True
                if len(unassigned_literals) == 1:

                    unit_literal = unassigned_literals[0]

                    success = assignment.enqueue(
                        unit_literal,
                        reason=clause_index
                    )

                    if not success:
                        return clause_index

                    self.propagation_count += 1

                    changed = True

            # No more forced assignments
            if not changed:
                return None
            