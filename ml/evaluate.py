import argparse
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from ml.dataset_generation import HEURISTICS, STATISTIC_KEYS


def _near_optimal_rate(eval_df, chosen_series, tolerance=1.15):
    conflict_matrix = np.column_stack(
        [eval_df[f"{h}_conflicts"].to_numpy(dtype=float) for h in HEURISTICS]
    )
    min_conflicts = np.min(conflict_matrix, axis=1)
    chosen_conflicts = np.array(
        [float(row[f"{h}_conflicts"]) for (_, row), h in zip(eval_df.iterrows(), chosen_series)]
    )
    within = chosen_conflicts <= (min_conflicts * tolerance + 1.0)
    return float(np.mean(within))


def evaluate_adaptive_vs_fixed(
    dataset_path="data/heuristic_dataset.csv",
    model_path="models/heuristic_selector.joblib",
    output_dir="artifacts/evaluation",
):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(dataset_path)
    bundle = joblib.load(model_path)
    model = bundle["model"]
    feature_cols = bundle["feature_columns"]
    test_indices = bundle.get("test_indices")

    eval_df = df.loc[test_indices].copy() if test_indices else df.copy()
    X_eval = eval_df[feature_cols].fillna(0.0)
    predicted_heuristics = model.predict(X_eval)
    eval_df["predicted_heuristic"] = predicted_heuristics

    print("=== Holdout Classification Metrics ===")
    print(f"Accuracy   : {accuracy_score(eval_df['best_heuristic'], predicted_heuristics):.4f}")
    print(f"Macro F1   : {f1_score(eval_df['best_heuristic'], predicted_heuristics, average='macro', zero_division=0):.4f}")
    print(f"Weighted F1: {f1_score(eval_df['best_heuristic'], predicted_heuristics, average='weighted', zero_division=0):.4f}")
    print(classification_report(eval_df["best_heuristic"], predicted_heuristics, zero_division=0))

    metrics = ["runtime_seconds", *STATISTIC_KEYS]
    rows_summary = []

    for strategy in HEURISTICS:
        summary = {"policy": f"fixed:{strategy}"}
        for m in metrics:
            col = f"{strategy}_{m}"
            summary[f"mean_{m}"] = float(eval_df[col].mean())
            summary[f"total_{m}"] = float(eval_df[col].sum())
        summary["oracle_match_rate"] = float(
            (eval_df["best_heuristic"] == strategy).mean()
        )
        summary["near_optimal_rate"] = _near_optimal_rate(
            eval_df, pd.Series([strategy] * len(eval_df), index=eval_df.index)
        )
        rows_summary.append(summary)

    adaptive_summary = {"policy": f"ml_adaptive ({bundle['model_name']})"}
    for m in metrics:
        vals = [
            float(row[f"{row['predicted_heuristic']}_{m}"])
            for _, row in eval_df.iterrows()
        ]
        adaptive_summary[f"mean_{m}"] = float(np.mean(vals))
        adaptive_summary[f"total_{m}"] = float(np.sum(vals))
    adaptive_summary["oracle_match_rate"] = float(
        (eval_df["predicted_heuristic"] == eval_df["best_heuristic"]).mean()
    )
    adaptive_summary["near_optimal_rate"] = _near_optimal_rate(
        eval_df, eval_df["predicted_heuristic"]
    )
    rows_summary.append(adaptive_summary)

    oracle_summary = {"policy": "oracle_best"}
    for m in metrics:
        vals = [
            float(row[f"{row['best_heuristic']}_{m}"])
            for _, row in eval_df.iterrows()
        ]
        oracle_summary[f"mean_{m}"] = float(np.mean(vals))
        oracle_summary[f"total_{m}"] = float(np.sum(vals))
    oracle_summary["oracle_match_rate"] = 1.0
    oracle_summary["near_optimal_rate"] = 1.0
    rows_summary.append(oracle_summary)

    summary_df = pd.DataFrame(rows_summary)
    summary_csv = out_dir / "comparison_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    cm = confusion_matrix(
        eval_df["best_heuristic"], eval_df["predicted_heuristic"], labels=HEURISTICS
    )
    cm_df = pd.DataFrame(
        cm,
        index=[f"actual:{h}" for h in HEURISTICS],
        columns=[f"pred:{h}" for h in HEURISTICS],
    )
    cm_df.to_csv(out_dir / "confusion_matrix.csv")

    if "instance_type" in eval_df.columns:
        regime_rows = []
        for regime, grp in eval_df.groupby("instance_type"):
            r_dict = {"instance_type": regime, "count": len(grp)}
            for h in HEURISTICS:
                r_dict[f"fixed:{h}_conflicts"] = float(grp[f"{h}_conflicts"].mean())
            r_dict["ml_adaptive_conflicts"] = float(
                np.mean([row[f"{row['predicted_heuristic']}_conflicts"] for _, row in grp.iterrows()])
            )
            r_dict["oracle_conflicts"] = float(
                np.mean([row[f"{row['best_heuristic']}_conflicts"] for _, row in grp.iterrows()])
            )
            regime_rows.append(r_dict)
        regime_df = pd.DataFrame(regime_rows)
        regime_df.to_csv(out_dir / "by_regime_conflicts.csv", index=False)
        print("\n=== Mean Conflicts by Instance Regime (Test Set) ===")
        print(regime_df.to_string(index=False))

    print("\n=== Evaluation Summary (Mean per Test Instance) ===")
    display_cols = [
        "policy",
        "mean_runtime_seconds",
        "mean_decisions",
        "mean_conflicts",
        "mean_propagations",
        "mean_learned_clauses",
        "mean_backtracks",
        "oracle_match_rate",
        "near_optimal_rate",
    ]
    print(summary_df[display_cols].to_string(index=False))

    print("\n=== Confusion Matrix (Rows=Actual Best, Cols=Predicted) ===")
    print(cm_df.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    policies = summary_df["policy"]

    axes[0].barh(policies, summary_df["mean_conflicts"])
    axes[0].set_title("Mean Conflicts (Lower is Better)")
    axes[0].set_xlabel("Conflicts")
    axes[0].invert_yaxis()

    axes[1].barh(policies, summary_df["mean_decisions"])
    axes[1].set_title("Mean Decisions (Lower is Better)")
    axes[1].set_xlabel("Decisions")
    axes[1].invert_yaxis()

    plt.tight_layout()
    chart_path = out_dir / "heuristic_comparison.png"
    plt.savefig(chart_path, dpi=150)
    plt.close(fig)
    print(f"\nSaved summary CSV to {summary_csv} and chart to {chart_path}")

    return summary_df


def main():
    parser = argparse.ArgumentParser(description="Evaluate ML heuristic selector vs fixed heuristics")
    parser.add_argument("--dataset", default="data/heuristic_dataset.csv")
    parser.add_argument("--model", default="models/heuristic_selector.joblib")
    parser.add_argument("--output-dir", default="artifacts/evaluation")
    args = parser.parse_args()

    evaluate_adaptive_vs_fixed(
        dataset_path=args.dataset,
        model_path=args.model,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
    