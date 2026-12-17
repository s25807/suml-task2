import json
import os
import tempfile
import urllib.request
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.svm import SVC

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "iris-model-zoo"
REGISTERED_MODEL_NAME = "IrisModel"
PROJECT_VERSION = "v1.0.0"
RANDOM_STATE = 42

APP_DIR = Path(__file__).resolve().parent / "app"
MODEL_PATH = APP_DIR / "model.joblib"
META_PATH = APP_DIR / "model_meta.json"

try:
    urllib.request.urlopen(f"{TRACKING_URI}/health", timeout=5).close()
except OSError as error:
    raise SystemExit(
        f"No MLflow server at {TRACKING_URI} ({error}).\n"
        "Start it in another terminal, from the project root:\n"
        " mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000"
    )

iris = load_iris()
X = iris.data
y = iris.target

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)

X_train, X_test, y_train, y_test = train_test_split(
    X_train, y_train, test_size=0.25, random_state=RANDOM_STATE, stratify=y_train
)

print("Training samples:  ", X_train.shape[0])
print("Validation samples:", X_val.shape[0])
print("Test samples:      ", X_test.shape[0])

candidates = {
    "Random Forest": (
        RandomForestClassifier,
        {"n_estimators": 100, "max_depth": None, "random_state": RANDOM_STATE},
        False,
    ),
    "Logistic Regression": (
        LogisticRegression,
        {"C": 1.0, "max_iter": 200},
        True,
    ),
    "SVM": (
        SVC,
        {"C": 1.0, "kernel": "rbf", "gamma": "scale", "probability": True,
         "random_state": RANDOM_STATE},
        True,
    ),
    "KNN": (
        KNeighborsClassifier,
        {"n_neighbors": 5, "weights": "uniform"},
        True,
    ),
}

mlflow.set_tracking_uri(TRACKING_URI)
mlflow.set_experiment(EXPERIMENT_NAME)

results = []

for name, (model_class, params, use_scaler) in candidates.items():
    steps = [("classifier", model_class(**params))]
    if use_scaler:
        steps.insert(0, ("scaler", StandardScaler()))
    model = Pipeline(steps)

    with mlflow.start_run(run_name=name) as run:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        metrics = {
            "accuracy": accuracy_score(y_val, y_pred),
            "f1_macro": f1_score(y_val, y_pred, average="macro"),
            "precision_macro": precision_score(y_val, y_pred, average="macro"),
            "recall_macro": recall_score(y_val, y_pred, average="macro"),
        }
        if hasattr(model, "predict_proba"):
            metrics["roc_auc_ovr_macro"] = roc_auc_score(
                y_val, model.predict_proba(X_val), multi_class="ovr", average="macro"
            )
            mlflow.set_tag("roc_auc", "calculated")
        else:
            mlflow.set_tag("roc_auc", "not calculated")

        mlflow.log_param("model_name", name)
        mlflow.log_params(params)
        mlflow.log_param("scaler", "StandardScaler" if use_scaler else "none")
        mlflow.log_metrics(metrics)
        mlflow.set_tags({
            "version": PROJECT_VERSION,
            "model_name": name,
            "evaluation_split": "validation",
        })

        with tempfile.TemporaryDirectory() as tmp_dir:
            cm = confusion_matrix(y_val, y_pred)
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=iris.target_names)
            disp.plot(cmap="Blues")
            disp.ax_.set_title(f"{name} - confusion matrix (validation)")
            disp.figure_.savefig(os.path.join(tmp_dir, "confusion_matrix.png"))
            plt.close(disp.figure_)

            report = classification_report(y_val, y_pred, target_names=iris.target_names)
            with open(os.path.join(tmp_dir, "classification_report.txt"), "w") as f:
                f.write(report)

            joblib.dump(model, os.path.join(tmp_dir, "model.joblib"))

            mlflow.log_artifacts(tmp_dir)

        model_info = mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_train[:2],
            skops_trusted_types=[
                "sklearn.tree._tree.Tree",
                "sklearn.neighbors._kd_tree.KDTree",
                "sklearn.metrics._dist_metrics.EuclideanDistance64",
            ],
        )

        print(f"\n{name}: " + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items()))

        results.append({
            "name": name,
            "model": model,
            "metrics": metrics,
            "run_id": run.info.run_id,
            "model_uri": model_info.model_uri,
        })

best = max(results, key=lambda r: r["metrics"]["f1_macro"])

registered = mlflow.register_model(best["model_uri"], REGISTERED_MODEL_NAME)

joblib.dump(best["model"], MODEL_PATH)

meta = {
    "best_model": best["name"],
    "metrics": {k: round(v, 4) for k, v in best["metrics"].items()},
    "evaluation_split": "validation",
    "mlflow_run_id": best["run_id"],
    "version": PROJECT_VERSION,
    "registered_model": REGISTERED_MODEL_NAME,
    "registry_version": registered.version,
}
with open(META_PATH, "w") as f:
    json.dump(meta, f, indent=2)

loaded_model = joblib.load(MODEL_PATH)
sample_prediction = loaded_model.predict([[5.1, 3.5, 1.4, 0.2]])[0]
print("\nSaved model prediction for [5.1, 3.5, 1.4, 0.2]:", iris.target_names[sample_prediction])

test_f1 = f1_score(y_test, loaded_model.predict(X_test), average="macro")
print(f"{best['name']} scored on the untouched test set: f1_macro={test_f1:.4f}")

print(f"\nBest model: {best['name']} (f1_macro={best['metrics']['f1_macro']:.4f})")
print(f"Registered {REGISTERED_MODEL_NAME} version {registered.version}")
