"""Train/evaluate baseline element-presence models with group-aware validation."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multioutput import MultiOutputClassifier

ROOT = Path(__file__).resolve().parents[1]
ELEMENTS = ["O", "Al", "Si", "Ti", "Cr", "Fe", "Ni", "Cu", "Zn"]


def main():
    data_path = ROOT / "data" / "synthetic_xps_depth_profiles.csv.gz"
    df = pd.read_csv(data_path)
    # Energy columns now have decimal suffixes (e.g. be_103.2), so sort as floats.
    feature_cols = sorted(
        [c for c in df.columns if c.startswith("be_")],
        key=lambda name: float(name[3:])
    )
    target_cols = [f"y_{el}" for el in ELEMENTS]
    X, y = df[feature_cols].to_numpy(), df[target_cols].to_numpy()
    groups = df["sample_id"].to_numpy()

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    candidates = {
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=220, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced", n_jobs=-1, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=220, min_samples_leaf=2, max_features="sqrt",
            class_weight="balanced", n_jobs=-1, random_state=42
        ),
    }

    results = {}
    fitted_models = {}
    for name, estimator in candidates.items():
        model = MultiOutputClassifier(estimator, n_jobs=-1)
        model.fit(X[train_idx], y[train_idx])
        pred = model.predict(X[test_idx])
        report = classification_report(
            y[test_idx], pred, target_names=ELEMENTS,
            output_dict=True, zero_division=0
        )
        results[name] = {
            "micro_f1": float(f1_score(y[test_idx], pred, average="micro", zero_division=0)),
            "macro_f1": float(f1_score(y[test_idx], pred, average="macro", zero_division=0)),
            "micro_precision": float(precision_score(y[test_idx], pred, average="micro", zero_division=0)),
            "micro_recall": float(recall_score(y[test_idx], pred, average="micro", zero_division=0)),
            "exact_match_accuracy": float(accuracy_score(y[test_idx], pred)),
            "per_element_f1": {el: float(report[el]["f1-score"]) for el in ELEMENTS},
        }
        fitted_models[name] = model

    best_name = max(results, key=lambda name: results[name]["macro_f1"])
    best_model = fitted_models[best_name]
    metrics = {
        "dataset": "synthetic only",
        "n_stacks": int(df.sample_id.nunique()),
        "n_spectra": int(len(df)),
        "n_energy_features": len(feature_cols),
        "n_train_stacks": int(pd.Series(groups[train_idx]).nunique()),
        "n_test_stacks": int(pd.Series(groups[test_idx]).nunique()),
        "split_strategy": "GroupShuffleSplit by sample_id; test_size=0.25; random_state=42",
        "model_comparison": results,
        "selected_model": best_name,
        "warning": (
            "Metrics measure recovery within this simplified synthetic simulator only. "
            "They are not evidence of performance on experimental XPS data."
        ),
    }

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump(
        {"model": best_model, "feature_columns": feature_cols, "elements": ELEMENTS,
         "selected_model": best_name},
        results_dir / "element_classifier.joblib", compress=3
    )
    print(json.dumps(metrics, indent=2))
    print(f"Saved {best_name} model to {results_dir / 'element_classifier.joblib'}")


if __name__ == "__main__":
    main()

