class CNFParser:
    """
    Parser for DIMACS CNF files.

    Converts a DIMACS CNF file into:
        - Number of variables
        - Number of clauses
        - List of clauses
    """

    def __init__(self):
        self.num_variables = 0
        self.num_clauses = 0
        self.clauses = []

    def parse_file(self, filepath):
        """Read and parse a DIMACS CNF file."""

        with open(filepath, "r") as file:
            lines = file.readlines()

        self.clauses = []
        self.num_variables = 0
        self.num_clauses = 0

        current_clause = []

        for line_number, line in enumerate(lines, start=1):

            line = line.strip()

            # Ignore empty lines and comments
            if not line or line.startswith("c"):
                continue

            # Read problem declaration
            if line.startswith("p"):
                parts = line.split()

                if len(parts) != 4 or parts[1] != "cnf":
                    raise ValueError(
                        f"Invalid DIMACS header at line {line_number}"
                    )

                self.num_variables = int(parts[2])
                self.num_clauses = int(parts[3])

                continue

            # Parse literals
            for token in line.split():

                literal = int(token)

                if literal == 0:
                    self.clauses.append(current_clause)
                    current_clause = []

                else:
                    if abs(literal) > self.num_variables:
                        raise ValueError(
                            f"Invalid variable index at line {line_number}"
                        )

                    current_clause.append(literal)

        if current_clause:
            raise ValueError("Clause is missing terminating 0")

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