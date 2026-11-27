import random
import time
from itertools import product

from solver.cdcl import CDCLSolver


def brute_force_sat(num_variables, clauses):
    """
    Determine SAT/UNSAT using exhaustive assignment enumeration.
    """

    for values in product([False, True], repeat=num_variables):

        assignment = {
            variable + 1: values[variable]
            for variable in range(num_variables)
        }

        formula_satisfied = True

        for clause in clauses:

            clause_satisfied = False

            for literal in clause:

                variable_value = assignment[abs(literal)]

                if literal < 0:
                    variable_value = not variable_value

                if variable_value:
                    clause_satisfied = True
                    break

            if not clause_satisfied:
                formula_satisfied = False
                break

        if formula_satisfied:
            return True

    return False


def verify_model(num_variables, clauses, model):
    """
    Verify that a SAT model satisfies every clause.
    """

    if len(model) != num_variables:
        return False

    for clause in clauses:

        satisfied = False

        for literal in clause:

            value = model[abs(literal)]

            if literal < 0:
                value = not value

            if value:
                satisfied = True
                break

        if not satisfied:
            return False

    return True


def generate_random_cnf(rng):
    """
    Generate a small random CNF formula.
    """

    num_variables = rng.randint(1, 5)
    num_clauses = rng.randint(0, 10)

    clauses = []

    for _ in range(num_clauses):

        clause_length = rng.randint(0, 4)

        clause = []

        for _ in range(clause_length):

            variable = rng.randint(1, num_variables)

            sign = rng.choice([-1, 1])

            clause.append(sign * variable)

        clauses.append(clause)

    return num_variables, clauses


def main():

    rng = random.Random(42)

    total_instances = 150

    scan_correct = 0
    watched_correct = 0
    agreement = 0

    sat_instances = 0
    unsat_instances = 0

    start_time = time.perf_counter()

    for instance in range(1, total_instances + 1):

        num_variables, clauses = generate_random_cnf(rng)

        # Ground truth using brute-force enumeration.
        expected_sat = brute_force_sat(
            num_variables,
            clauses
        )

        # Run original scan-based solver.
        scan_solver = CDCLSolver(
            num_variables,
            clauses,
            propagation="scan"
        )

        scan_result = scan_solver.solve()

        # Run watched-literal solver.
        watched_solver = CDCLSolver(
            num_variables,
            clauses,
            propagation="watched"
        )

        watched_result = watched_solver.solve()

        expected_status = "SAT" if expected_sat else "UNSAT"

        # Check scan-based solver.
        if scan_result["status"] == expected_status:

            if expected_sat:

                if verify_model(
                    num_variables,
                    clauses,
                    scan_result["model"]
                ):
                    scan_correct += 1

            else:
                scan_correct += 1

        # Check watched-literal solver.
        if watched_result["status"] == expected_status:

            if expected_sat:

                if verify_model(
                    num_variables,
                    clauses,
                    watched_result["model"]
                ):
                    watched_correct += 1

            else:
                watched_correct += 1

        # Compare both implementations.
        if scan_result["status"] == watched_result["status"]:
            agreement += 1

        if expected_sat:
            sat_instances += 1
        else:
            unsat_instances += 1

        # Print failures immediately.
        if (
            scan_result["status"] != expected_status
            or watched_result["status"] != expected_status
        ):

            print("\nVALIDATION FAILURE")
            print("Instance:", instance)
            print("Variables:", num_variables)
            print("Clauses:", clauses)
            print("Expected:", expected_status)
            print("Scan result:", scan_result)
            print("Watched result:", watched_result)

            break

    elapsed = time.perf_counter() - start_time

    print("\n========== RANDOMIZED VALIDATION ==========")

    print("Total instances:", total_instances)
    print("SAT instances:", sat_instances)
    print("UNSAT instances:", unsat_instances)

    print("\nScan solver:")
    print(f"Correct results: {scan_correct}/{total_instances}")

    print("\nWatched solver:")
    print(f"Correct results: {watched_correct}/{total_instances}")

    print("\nAgreement:")
    print(f"Matching results: {agreement}/{total_instances}")

    print(f"\nTotal execution time: {elapsed:.4f} seconds")

    if (
        scan_correct == total_instances
        and watched_correct == total_instances
        and agreement == total_instances
    ):

        print("\nSUCCESS: All randomized validation checks passed.")

    else:

        print("\nFAILURE: Randomized validation did not pass completely.")


if __name__ == "__main__":
    main()
    