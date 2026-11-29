import argparse
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from features.feature_analysis import FEATURE_COLUMNS


def train_heuristic_selector(
    dataset_path="data/heuristic_dataset.csv",
    model_output_path="models/heuristic_selector.joblib",
    test_size=0.20,
    random_state=42,
    min_conflict_margin=0,
):
    df = pd.read_csv(dataset_path)
    if min_conflict_margin > 0 and "conflict_margin" in df.columns:
        df = df[df["conflict_margin"] >= min_conflict_margin].copy()
        print(f"Filtered to {len(df)} instances with conflict_margin >= {min_conflict_margin}")

    feature_cols = [col for col in FEATURE_COLUMNS if col in df.columns]

    X = df[feature_cols].fillna(0.0)
    y = df["best_heuristic"].astype(str)

    class_counts = y.value_counts()
    can_stratify = bool((class_counts >= 2).all())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if can_stratify else None,
    )

    candidates = {
        "random_forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.85,
            random_state=random_state,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=10,
            random_state=random_state,
        ),
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)),
        ]),
    }

    min_class_count = int(y_train.value_counts().min())
    n_splits = max(2, min(5, min_class_count))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    best_name = None
    best_model = None
    best_cv_score = -1.0

    print("=== Cross-Validation Results (Macro F1) ===")
    for name, model in candidates.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro")
        mean_score = float(scores.mean())
        print(f"  {name:22s}: {mean_score:.4f} (+/- {scores.std():.4f})")
        if mean_score > best_cv_score:
            best_cv_score = mean_score
            best_name = name
            best_model = model

    best_model.fit(X_train, y_train)
    y_pred = best_model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print(f"\nSelected Best Model: {best_name}")
    print(f"Holdout Accuracy   : {acc:.4f}")
    print(f"Holdout Macro F1   : {macro_f1:.4f}")
    print(f"Holdout Weighted F1: {weighted_f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    bundle = {
        "model_name": best_name,
        "model": best_model,
        "feature_columns": feature_cols,
        "test_indices": list(X_test.index),
        "dataset_path": str(dataset_path),
    }

    out_path = Path(model_output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path)
    print(f"Saved model bundle to {out_path}")

    return bundle


def main():
    parser = argparse.ArgumentParser(description="Train ML heuristic selector")
    parser.add_argument("--dataset", default="data/heuristic_dataset.csv")
    parser.add_argument("--model-output", default="models/heuristic_selector.joblib")
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--min-margin", type=int, default=0)
    args = parser.parse_args()

    train_heuristic_selector(
        dataset_path=args.dataset,
        model_output_path=args.model_output,
        test_size=args.test_size,
        min_conflict_margin=args.min_margin,
    )


if __name__ == "__main__":
    main()
    