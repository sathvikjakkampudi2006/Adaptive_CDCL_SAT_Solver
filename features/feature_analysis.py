from pathlib import Path
import pandas as pd

FEATURE_COLUMNS = [
    "num_variables",
    "num_clauses",
    "total_literal_occurrences",
    "clause_variable_ratio",
    "average_clause_length",
    "median_clause_length",
    "minimum_clause_length",
    "maximum_clause_length",
    "clause_length_std",
    "unit_clauses",
    "binary_clauses",
    "ternary_clauses",
    "long_clauses",
    "empty_clauses",
    "unit_clause_ratio",
    "binary_clause_ratio",
    "ternary_clause_ratio",
    "long_clause_ratio",
    "empty_clause_ratio",
    "positive_literals",
    "negative_literals",
    "positive_literal_ratio",
    "negative_literal_ratio",
    "literal_polarity_imbalance",
    "appearing_variables",
    "zero_occurrence_variables",
    "appearing_variable_ratio",
    "zero_occurrence_variable_ratio",
    "average_variable_occurrences",
    "minimum_variable_occurrences",
    "maximum_variable_occurrences",
    "variable_occurrence_std",
    "variable_occurrence_cv",
]


def analyze_features(
    dataset_path="data/heuristic_dataset.csv",
    output_dir="artifacts/feature_analysis",
):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dataset_path)
    available_features = [col for col in FEATURE_COLUMNS if col in df.columns]

    class_means = df.groupby("best_heuristic")[available_features].mean().T
    class_means.to_csv(out_dir / "feature_means_by_heuristic.csv")

    class_separation = class_means.var(axis=1).sort_values(ascending=False)
    sep_df = class_separation.reset_index()
    sep_df.columns = ["feature", "between_class_variance"]
    sep_df.to_csv(out_dir / "feature_class_separation.csv", index=False)

    conflict_cols = [c for c in df.columns if c.endswith("_conflicts")]
    if conflict_cols:
        df = df.copy()
        df["mean_conflicts"] = df[conflict_cols].mean(axis=1)
        corr = (
            df[available_features + ["mean_conflicts"]]
            .corr(numeric_only=True)["mean_conflicts"]
            .drop("mean_conflicts")
            .sort_values(key=lambda s: s.abs(), ascending=False)
        )
        corr_df = corr.reset_index()
        corr_df.columns = ["feature", "corr_with_mean_conflicts"]
        corr_df.to_csv(out_dir / "feature_conflict_correlation.csv", index=False)

    print("Top features separating winning heuristics:")
    print(sep_df.head(10).to_string(index=False))
    return sep_df


if __name__ == "__main__":
    analyze_features()
    