class DecisionMaker:
    """
    Selects the next unassigned variable.

    Initial strategy:
    First Unassigned Variable.
    """

    def choose_literal(self, clauses, assignment):

        # Find the first unassigned variable
        for variable in range(1, assignment.num_variables + 1):

            if assignment.values[variable] == 0:

                # Initially choose positive polarity
                return variable

        # All variables are assigned
        return None
    