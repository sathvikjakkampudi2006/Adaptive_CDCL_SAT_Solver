import argparse
import joblib
import pandas as pd

from features.feature_extraction import extract_cnf_features
from solver.cdcl import CDCLSolver
from solver.cnf_parser import CNFParser


def predict_heuristic(num_variables, clauses, model_path="models/heuristic_selector.joblib"):
    bundle = joblib.load(model_path)
    model = bundle["model"]
    feature_cols = bundle["feature_columns"]

    feats = extract_cnf_features(num_variables, clauses)
    row = pd.DataFrame([{col: feats.get(col, 0.0) for col in feature_cols}])
    predicted = model.predict(row)[0]
    return predicted, bundle["model_name"]


def main():
    parser_cli = argparse.ArgumentParser(
        description="Adaptive CDCL SAT Solver with ML-based Heuristic Selection"
    )
    parser_cli.add_argument(
        "cnf_file",
        nargs="?",
        default="data/benchmarks/sample.cnf",
        help="Path to DIMACS CNF file",
    )
    parser_cli.add_argument(
        "--strategy",
        default="first",
        choices=["first", "dlis", "jeroslow_wang", "vsids"],
        help="Fixed branching heuristic (ignored if --adaptive is set)",
    )
    parser_cli.add_argument(
        "--propagation",
        default="watched",
        choices=["scan", "watched"],
        help="Unit propagation mode",
    )
    parser_cli.add_argument(
        "--adaptive",
        action="store_true",
        help="Select branching heuristic using trained ML model",
    )
    parser_cli.add_argument(
        "--model-path",
        default="models/heuristic_selector.joblib",
        help="Path to saved ML heuristic selector",
    )

    args = parser_cli.parse_args()

    cnf_parser = CNFParser()
    formula = cnf_parser.parse_file(args.cnf_file)

    print("\n========== CNF INPUT ==========")
    print("File:", args.cnf_file)
    print("Variables:", formula["num_variables"])
    print("Clauses:", formula["num_clauses"])

    selected_strategy = args.strategy
    if args.adaptive:
        selected_strategy, model_name = predict_heuristic(
            formula["num_variables"],
            formula["clauses"],
            model_path=args.model_path,
        )
        print(f"ML Selector ({model_name}) chose heuristic: {selected_strategy}")
    else:
        print(f"Using fixed heuristic: {selected_strategy}")

    solver = CDCLSolver(
        num_variables=formula["num_variables"],
        clauses=formula["clauses"],
        strategy=selected_strategy,
        propagation=args.propagation,
    )
    result = solver.solve()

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
    