import json
from pathlib import Path

import streamlit as st

from predict import predict

META_PATH = Path(__file__).resolve().parent / "model_meta.json"
MLFLOW_UI_URL = "http://localhost:5000"

meta = json.loads(META_PATH.read_text())

st.title("Iris Species Predictor")
st.write(
    "Enter the measurements of an iris flower (in centimeters) and click "
    f"**Predict**. The app uses a trained {meta['best_model']} model to predict "
    "whether the flower is *Setosa*, *Versicolor* or *Virginica*."
)

sepal_length = st.number_input("Sepal length (cm)", min_value=0.0, value=5.1, step=0.1)
sepal_width = st.number_input("Sepal width (cm)", min_value=0.0, value=3.5, step=0.1)
petal_length = st.number_input("Petal length (cm)", min_value=0.0, value=1.4, step=0.1)
petal_width = st.number_input("Petal width (cm)", min_value=0.0, value=0.2, step=0.1)

if st.button("Predict"):
    features = [sepal_length, sepal_width, petal_length, petal_width]
    species = predict(features)
    st.success(f"Predicted species: {species.capitalize()}")

st.divider()
st.caption(f"Version: {meta['version']}")
st.caption(f"Best model: {meta['best_model']}")
st.caption(f"MLflow run: {meta['mlflow_run_id']}")
st.caption(f"Registry: {meta['registered_model']} version {meta['registry_version']}")
st.caption(f"Accuracy: {meta['metrics']['accuracy']:.3f}")
st.markdown(f"[Open MLflow UI]({MLFLOW_UI_URL})")
