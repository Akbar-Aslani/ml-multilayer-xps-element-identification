"""Streamlit demo for the synthetic-trained multilayer XPS classifier."""
from pathlib import Path
import gzip
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "results" / "element_classifier.joblib"
DATA_PATH = ROOT / "data" / "synthetic_xps_depth_profiles.csv.gz"

st.set_page_config(page_title="Multilayer XPS Element Demo", page_icon="🔬", layout="wide")
st.title("ML-assisted element identification in multilayer XPS")
st.caption("Interactive demonstration using a model trained exclusively on synthetic spectra.")

st.warning(
    "Research limitation: this model is trained on a simplified synthetic simulator. "
    "Predictions on experimental XPS data are not validated and must not be interpreted "
    "as reliable material identification."
)

if not MODEL_PATH.exists():
    st.error("Trained model not found. Run `python src/train_model.py` from the project root first.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
features = bundle["feature_columns"]
elements = bundle["elements"]

mode = st.radio("Choose input", ["Explore a generated example", "Upload a CSV"], horizontal=True)
if mode == "Explore a generated example":
    if not DATA_PATH.exists():
        st.error("Synthetic dataset not found. Run `python src/generate_data.py` first.")
        st.stop()
    data = pd.read_csv(DATA_PATH)
    sample_ids = sorted(data.sample_id.unique())
    sample_id = st.selectbox("Synthetic sample", sample_ids, index=0)
    frame = data[data.sample_id == sample_id].copy().sort_values("sputter_depth_nm")
else:
    uploaded = st.file_uploader("Upload CSV with the same `be_<energy>` columns as the training dataset", type=["csv", "gz"])
    if uploaded is None:
        st.info("Upload a CSV to continue. Required features are the binding-energy columns used during training.")
        st.stop()
    try:
        frame = pd.read_csv(uploaded, compression="infer")
    except Exception as exc:
        st.error(f"Could not read file: {exc}")
        st.stop()
    missing = [c for c in features if c not in frame.columns]
    if missing:
        st.error(f"Missing {len(missing)} required spectral columns. Example: {missing[:5]}")
        st.stop()

X = frame[features].apply(pd.to_numeric, errors="coerce")
if X.isna().any().any():
    st.error("Spectral feature columns contain missing or non-numeric values.")
    st.stop()

pred = model.predict(X.to_numpy())
probabilities = model.predict_proba(X.to_numpy())
out = pd.DataFrame({
    "sputter_depth_nm": frame["sputter_depth_nm"] if "sputter_depth_nm" in frame else np.arange(len(frame))
})
for j, element in enumerate(elements):
    out[element] = ["Present" if value else "Absent" for value in pred[:, j]]
    # MultiOutputClassifier returns one probability matrix per target.
    classes = model.estimators_[j].classes_
    positive_col = list(classes).index(1) if 1 in classes else None
    out[f"{element}_probability"] = probabilities[j][:, positive_col] if positive_col is not None else 0.0

st.subheader("Predicted elemental presence by sputter depth")
st.dataframe(out[["sputter_depth_nm"] + elements], use_container_width=True)
st.subheader("Predicted presence probabilities")
prob_cols = [f"{e}_probability" for e in elements]
chart = out.set_index("sputter_depth_nm")[prob_cols].rename(columns=lambda c: c.replace("_probability", ""))
st.line_chart(chart, use_container_width=True)

st.download_button(
    "Download predictions as CSV",
    data=out.to_csv(index=False).encode("utf-8"),
    file_name="xps_element_predictions.csv",
    mime="text/csv"
)
st.caption("The probability values are model scores, not calibrated physical probabilities or uncertainty intervals.")
