"""Train/evaluate the baseline element-presence classifier with group-aware validation."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multioutput import MultiOutputClassifier

ROOT = Path(__file__).resolve().parents[1]
ELEMENTS = ["O", "Al", "Si", "Ti", "Cr", "Fe", "Ni", "Cu", "Zn"]

def main():
    data_path = ROOT / "data" / "synthetic_xps_depth_profiles.csv.gz"
    df = pd.read_csv(data_path)
    feature_cols = sorted([c for c in df.columns if c.startswith("be_")], key=lambda x: int(x[3:]))
    target_cols = [f"y_{el}" for el in ELEMENTS]
    X, y = df[feature_cols].to_numpy(), df[target_cols].to_numpy()
    groups = df["sample_id"].to_numpy()

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    model = MultiOutputClassifier(ExtraTreesClassifier(
        n_estimators=220, min_samples_leaf=2, max_features="sqrt",
        class_weight="balanced", n_jobs=-1, random_state=42
    ))
    model.fit(X[train_idx], y[train_idx])
    pred = model.predict(X[test_idx])
    report = classification_report(y[test_idx], pred, target_names=ELEMENTS,
                                   output_dict=True, zero_division=0)
    metrics = {
        "dataset": "synthetic only",
        "n_stacks": int(df.sample_id.nunique()),
        "n_spectra": int(len(df)),
        "n_train_spectra": int(len(train_idx)),
        "n_test_spectra": int(len(test_idx)),
        "n_train_stacks": int(pd.Series(groups[train_idx]).nunique()),
        "n_test_stacks": int(pd.Series(groups[test_idx]).nunique()),
        "split_strategy": "GroupShuffleSplit by sample_id; test_size=0.25; random_state=42",
        "micro_f1": float(f1_score(y[test_idx], pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y[test_idx], pred, average="macro", zero_division=0)),
        "micro_precision": float(precision_score(y[test_idx], pred, average="micro", zero_division=0)),
        "micro_recall": float(recall_score(y[test_idx], pred, average="micro", zero_division=0)),
        "exact_match_accuracy": float(accuracy_score(y[test_idx], pred)),
        "per_element_f1": {el: float(report[el]["f1-score"]) for el in ELEMENTS},
        "warning": "These metrics measure recovery within this simplified synthetic simulator only; they are not experimental XPS performance."
    }
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)
    (results_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump({"model": model, "feature_columns": feature_cols, "elements": ELEMENTS},
                results_dir / "element_classifier.joblib", compress=3)

    # Plot one held-out stack's ground truth and prediction for visual inspection.
    test_df = df.iloc[test_idx].copy()
    test_df["prediction"] = list(pred)
    sample_id = test_df.sample_id.iloc[0]
    sample = test_df[test_df.sample_id == sample_id].sort_values("sputter_depth_nm")
    fig = None
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for j, el in enumerate(ELEMENTS):
            truth = sample[f"y_{el}"].to_numpy()
            predicted = np.array([v[j] for v in sample["prediction"]])
            if truth.max() or predicted.max():
                ax.step(sample.sputter_depth_nm, truth + j*1.15, where="mid", label=f"{el} true")
                ax.plot(sample.sputter_depth_nm, predicted + j*1.15, "o", ms=2, alpha=.65, label=f"{el} pred")
        ax.set(xlabel="Sputter depth (nm)", ylabel="Element labels (offset)",
               title=f"Held-out synthetic stack {sample_id}: true vs predicted")
        ax.legend(ncol=3, fontsize=7)
        fig.tight_layout()
        fig.savefig(results_dir / "heldout_prediction_example.png", dpi=160)
        plt.close(fig)
    except ImportError:
        pass
    print(json.dumps(metrics, indent=2))
    print(f"Saved model to {results_dir / 'element_classifier.joblib'}")

if __name__ == "__main__":
    main()
