class Assignment:
    """
    Maintains variable assignments, decision levels,
    reasons and the assignment trail.
    """

    def __init__(self, num_variables):

        self.num_variables = num_variables

        # 0 = Unassigned
        # 1 = True
        # -1 = False
        self.values = [0] * (num_variables + 1)

        # Decision level of each variable
        self.levels = [0] * (num_variables + 1)

        # Clause responsible for each assignment
        self.reasons = [None] * (num_variables + 1)

        # Chronological assignment trail
        self.trail = []

        # Starting positions of decision levels
        self.trail_lim = []

    @property
    def current_level(self):
        """Return the current decision level."""
        return len(self.trail_lim)

    def value(self, literal):
        """
        Return the truth value of a literal.

        True  -> 1
        False -> -1
        Unassigned -> 0
        """

        variable = abs(literal)

        if variable < 1 or variable > self.num_variables:
            raise ValueError("Invalid variable index")

        value = self.values[variable]

        if literal < 0:
            value = -value

        return value

    def enqueue(self, literal, reason=None):
        """
        Assign a literal.

        reason=None means it is a decision.
        Otherwise, reason is the clause index
        responsible for the implication.

        Returns:
            True  -> Assignment successful
            False -> Contradiction detected
        """

        variable = abs(literal)

        if variable < 1 or variable > self.num_variables:
            raise ValueError("Invalid variable index")

        desired_value = 1 if literal > 0 else -1

        # Check whether variable is already assigned
        if self.values[variable] != 0:

            return self.values[variable] == desired_value

        # Record assignment
        self.values[variable] = desired_value

        # Record decision level
        self.levels[variable] = self.current_level

        # Record reason
        self.reasons[variable] = reason

        # Add literal to trail
        self.trail.append(literal)

        return True

    def new_decision_level(self):
        """Start a new decision level."""

        self.trail_lim.append(len(self.trail))

    def backtrack(self, target_level):
        """
        Remove assignments above target_level.

        Assignments at or below the target level
        are preserved.
        """

        if target_level < 0 or target_level > self.current_level:
            raise ValueError("Invalid backtracking level")

        if target_level == self.current_level:
            return

        # Find where assignments of higher levels begin
        target_index = self.trail_lim[target_level]

        # Remove assignments in reverse order
        for literal in reversed(self.trail[target_index:]):

            variable = abs(literal)

            self.values[variable] = 0
            self.levels[variable] = 0
            self.reasons[variable] = None

        # Remove higher-level trail entries
        self.trail = self.trail[:target_index]

        # Remove higher decision levels
        self.trail_lim = self.trail_lim[:target_level]

    def display(self):
        """Display the current assignment state."""

        print("\n========== ASSIGNMENT STATE ==========")

        print("Current Decision Level:", self.current_level)

        print("\nVariable Assignments:")

        for variable in range(1, self.num_variables + 1):

            value = self.values[variable]

            if value == 0:
                status = "Unassigned"
            elif value == 1:
                status = "True"
            else:
                status = "False"

            print(
                f"x{variable}: {status} | "
                f"Level: {self.levels[variable]} | "
                f"Reason: {self.reasons[variable]}"
            )

        print("\nTrail:", self.trail)

        print("Trail Limits:", self.trail_lim)

        print("======================================")
        