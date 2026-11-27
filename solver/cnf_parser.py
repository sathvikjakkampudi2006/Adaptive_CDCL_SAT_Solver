class CNFParser:
    """
    Streaming parser for DIMACS CNF files.

    Converts a DIMACS CNF file into:
        - Number of variables
        - Number of clauses
        - List of clauses

    Clauses can span multiple lines, and multiple clauses
    can appear on the same line.
    """

    def __init__(self):
        self.num_variables = 0
        self.num_clauses = 0
        self.clauses = []

    def parse_file(self, filepath):
        """
        Read and parse a DIMACS CNF file one line at a time.

        Returns:
            {
                "num_variables": int,
                "num_clauses": int,
                "clauses": list[list[int]]
            }

        Raises:
            ValueError: If the DIMACS file is malformed.
        """

        # Reset parser state so the same parser can be reused.
        self.num_variables = 0
        self.num_clauses = 0
        self.clauses = []

        current_clause = []
        header_found = False

        with open(filepath, "r", encoding="utf-8") as file:

            for line_number, line in enumerate(file, start=1):

                line = line.strip()

                # Ignore blank lines and comment lines.
                if not line or line.startswith("c"):
                    continue

                parts = line.split()

                # Process the problem declaration.
                if parts[0] == "p":

                    if header_found:
                        raise ValueError(
                            f"Duplicate DIMACS header at line {line_number}"
                        )

                    if self.clauses or current_clause:
                        raise ValueError(
                            f"DIMACS header appears after clause data "
                            f"at line {line_number}"
                        )

                    if (
                        len(parts) != 4
                        or parts[1] != "cnf"
                    ):
                        raise ValueError(
                            f"Invalid DIMACS header at line {line_number}"
                        )

                    try:
                        num_variables = int(parts[2])
                        num_clauses = int(parts[3])

                    except ValueError:
                        raise ValueError(
                            f"Non-integer value in DIMACS header "
                            f"at line {line_number}"
                        )

                    if num_variables < 0 or num_clauses < 0:
                        raise ValueError(
                            f"Negative variable or clause count "
                            f"at line {line_number}"
                        )

                    self.num_variables = num_variables
                    self.num_clauses = num_clauses
                    header_found = True

                    continue

                # Clause data cannot appear before the header.
                if not header_found:
                    raise ValueError(
                        f"Clause data encountered before DIMACS header "
                        f"at line {line_number}"
                    )

                # Process literal tokens.
                for token in parts:

                    try:
                        literal = int(token)

                    except ValueError:
                        raise ValueError(
                            f"Invalid literal '{token}' "
                            f"at line {line_number}"
                        )

                    # Zero terminates the current clause.
                    if literal == 0:

                        self.clauses.append(current_clause)
                        current_clause = []

                        if len(self.clauses) > self.num_clauses:
                            raise ValueError(
                                f"More clauses found than declared "
                                f"in the DIMACS header at line {line_number}"
                            )

                    else:

                        if abs(literal) > self.num_variables:
                            raise ValueError(
                                f"Invalid variable index {literal} "
                                f"at line {line_number}"
                            )

                        current_clause.append(literal)

        # Validate that a header was present.
        if not header_found:
            raise ValueError("DIMACS problem header is missing")

        # Every non-empty clause must end with zero.
        if current_clause:
            raise ValueError(
                "Clause is missing terminating 0"
            )

        # Validate the declared clause count.
        if len(self.clauses) != self.num_clauses:
            raise ValueError(
                f"Expected {self.num_clauses} clauses, "
                f"but found {len(self.clauses)}"
            )

        return {
            "num_variables": self.num_variables,
            "num_clauses": self.num_clauses,
            "clauses": self.clauses
        }
    