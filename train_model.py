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
import matplotlib
matplotlib.use("Agg")  # render without a display (servers, CI)
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
ELEMENTS = ["O", "Al", "Si", "Ti", "Cr", "Fe", "Ni", "Cu", "Zn"]

# Colour-blind-safe (Okabe-Ito); distinct markers also work in greyscale.
MODEL_STYLES = {
    "Extra Trees": {"color": "#0072B2", "marker": "o"},
    "Random Forest": {"color": "#D55E00", "marker": "D"},
}


def plot_element_f1(results, n_test_stacks, out_dir):
    """Save a dot plot of per-element F1 scores as PNG and SVG."""
    names = list(results)
    scores = np.array([[results[n]["per_element_f1"][el] for el in ELEMENTS]
                       for n in names])
    order = np.argsort(-scores.mean(axis=0), kind="stable")  # best element on top
    y = np.arange(len(ELEMENTS))

    # Dots encode position, not length, so the axis may start above zero.
    x_min = max(0.0, np.floor((scores.min() - 0.03) * 20) / 20)

    style = {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "svg.fonttype": "none",
    }
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(8, 5.5))

        # Connector showing the gap between models for each element
        ax.hlines(y, scores.min(axis=0)[order], scores.max(axis=0)[order],
                  color="#BBBBBB", linewidth=2, zorder=1)

        for name, model_scores in zip(names, scores):
            macro = results[name]["macro_f1"]
            ax.scatter(model_scores[order], y, s=60, zorder=2, alpha=0.9,
                       label=f"{name} (macro-F1 = {macro:.3f})",
                       **MODEL_STYLES[name])

        ax.set_yticks(y, [ELEMENTS[i] for i in order])
        ax.invert_yaxis()
        ax.set_xlim(x_min, 1.01)
        ax.set_xlabel("F1 score" + (" (axis truncated)" if x_min > 0 else ""))
        ax.grid(axis="x", color="#E5E5E5", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)

        # Exact values in aligned columns to the right of the axes
        for col, (name, model_scores) in enumerate(zip(names, scores)):
            x_text = 1.08 + col * 0.14
            color = MODEL_STYLES[name]["color"]
            ax.text(x_text, 1.02, "".join(w[0] for w in name.split()),
                    transform=ax.transAxes, ha="center", va="bottom",
                    color=color, fontweight="bold")
            for row, i in enumerate(order):
                ax.text(x_text, row, f"{model_scores[i]:.3f}",
                        transform=ax.get_yaxis_transform(),
                        ha="center", va="center", color=color, fontsize=10)

        fig.subplots_adjust(left=0.08, right=0.77, top=0.81, bottom=0.15)
        fig.text(0.08, 0.95, "Element detection in synthetic XPS spectra",
                 fontsize=15, fontweight="bold")
        fig.text(0.08, 0.905,
                 f"Per-element F1 on {n_test_stacks} held-out sample stacks",
                 fontsize=11, color="#555555")
        ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=2,
                  frameon=False, fontsize=10, handletextpad=0.3)
        fig.text(0.08, 0.025,
                 "Simulated data only"
                 "experimental XPS.", fontsize=9, color="#777777")

        paths = [out_dir / f"element_f1_comparison.{ext}" for ext in ("png", "svg")]
        for path in paths:
            fig.savefig(path, dpi=300, facecolor="white")
        plt.close(fig)
    return paths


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

    for path in plot_element_f1(results, metrics["n_test_stacks"], results_dir):
        print(f"Saved evaluation plot to {path}")


if __name__ == "__main__":
    main()
