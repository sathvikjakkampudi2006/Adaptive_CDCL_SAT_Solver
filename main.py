from solver.cnf_parser import CNFParser
from solver.cdcl import CDCLSolver


def main():

    # Step 1: Parse CNF input
    parser = CNFParser()

    formula = parser.parse_file(
        "data/benchmarks/sample.cnf"
    )

    print("\n========== CNF INPUT ==========")

    print("Variables:", formula["num_variables"])
    print("Clauses:", formula["num_clauses"])

    # Step 2: Initialize CDCL solver
    solver = CDCLSolver(
        formula["num_variables"],
        formula["clauses"]
    )

    # Step 3: Solve
    result = solver.solve()

    # Step 4: Display results
    print("\n========== CDCL SOLVER RESULTS ==========")

    print("Result:", result["status"])

    if result["status"] == "SAT":

        print("\nSatisfying Assignment:")

        for variable, value in result["model"].items():

            print(f"x{variable} = {value}")

    print("\n========== PERFORMANCE STATISTICS ==========")

    print("Decisions:", result["decisions"])
    print("Conflicts:", result["conflicts"])
    print("Propagations:", result["propagations"])
    print("Learned Clauses:", result["learned_clauses"])
    print("Backtracks:", result["backtracks"])


if __name__ == "__main__":
    main()
    