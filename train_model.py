import json
import tempfile
import urllib.request
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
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

TRUSTED_TYPES = [
    "sklearn.tree._tree.Tree",
    "sklearn.neighbors._kd_tree.KDTree",
    "sklearn.metrics._dist_metrics.EuclideanDistance64",
]

PARAMS = {
    "Random Forest": {
        "n_estimators": 100,
        "max_depth": 3,
        "random_state": RANDOM_STATE,
    },
    "Logistic Regression": {"C": 1.0, "max_iter": 200},
    "SVM": {"C": 1.0, "kernel": "rbf", "gamma": "scale"},
    "KNN": {"n_neighbors": 5, "weights": "uniform"},
}


def build_models():
    return {
        "Random Forest": RandomForestClassifier(**PARAMS["Random Forest"]),
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(**PARAMS["Logistic Regression"])
        ),
        "SVM": make_pipeline(StandardScaler(), SVC(**PARAMS["SVM"])),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(**PARAMS["KNN"])),
    }


def calculate_metrics(model, X, y):
    y_pred = model.predict(X)

    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(X)
    else:
        scores = model.decision_function(X)
    y_one_vs_rest = label_binarize(y, classes=model.classes_)

    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "f1_macro": float(f1_score(y, y_pred, average="macro")),
        "precision_macro": float(precision_score(y, y_pred, average="macro")),
        "recall_macro": float(recall_score(y, y_pred, average="macro")),
        "roc_auc_ovr_macro": float(
            roc_auc_score(y_one_vs_rest, scores, average="macro")
        ),
    }


def log_artifacts(name, model, X, y, class_names):
    y_pred = model.predict(X)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        display = ConfusionMatrixDisplay.from_predictions(
            y, y_pred, display_labels=class_names, cmap="Blues"
        )
        display.ax_.set_title(f"{name} (validation set)")
        display.figure_.tight_layout()
        display.figure_.savefig(tmp / "confusion_matrix.png")
        plt.close(display.figure_)

        report = classification_report(y, y_pred, target_names=class_names, digits=3)
        (tmp / "classification_report.txt").write_text(report)

        joblib.dump(model, tmp / "model.joblib")

        mlflow.log_artifacts(str(tmp))


def train_and_log(name, model, X_train, y_train, X_val, y_val, class_names):
    with mlflow.start_run(run_name=name) as run:
        model.fit(X_train, y_train)
        metrics = calculate_metrics(model, X_val, y_val)

        mlflow.log_param("model_name", name)
        mlflow.log_params(PARAMS[name])
        mlflow.log_metrics(metrics)
        mlflow.set_tags(
            {
                "version": PROJECT_VERSION,
                "dataset": "iris",
                "metrics_split": "validation",
            }
        )
        log_artifacts(name, model, X_val, y_val, class_names)
        model_info = mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=X_train[:2],
            skops_trusted_types=TRUSTED_TYPES,
        )

    return {
        "name": name,
        "model": model,
        "metrics": metrics,
        "run_id": run.info.run_id,
        "model_uri": model_info.model_uri,
    }


def check_server():
    try:
        urllib.request.urlopen(f"{TRACKING_URI}/health", timeout=5).close()
    except OSError as error:
        raise SystemExit(
            f"No MLflow server at {TRACKING_URI} ({error}).\n"
            "Start it in another terminal, from the project root:\n"
            "  mlflow server --backend-store-uri sqlite:///mlflow.db --port 5000"
        )


def main():
    check_server()
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    iris = load_iris()
    class_names = [str(name) for name in iris.target_names]
    X_rest, X_test, y_rest, y_test = train_test_split(
        iris.data,
        iris.target,
        test_size=0.20,
        stratify=iris.target,
        random_state=RANDOM_STATE,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=RANDOM_STATE
    )
    print(f"Samples: {len(X_train)} train, {len(X_val)} validation, {len(X_test)} test")

    results = [
        train_and_log(name, model, X_train, y_train, X_val, y_val, class_names)
        for name, model in build_models().items()
    ]

    print("\nValidation results:")
    for result in results:
        m = result["metrics"]
        print(
            f"  {result['name']:<20} f1_macro={m['f1_macro']:.4f}  "
            f"accuracy={m['accuracy']:.4f}  roc_auc={m['roc_auc_ovr_macro']:.4f}"
        )

    def selection_key(result):
        m = result["metrics"]
        return round(m["f1_macro"], 9), round(m["roc_auc_ovr_macro"], 9)

    best = max(results, key=selection_key)
    best_f1 = best["metrics"]["f1_macro"]
    tied = [r["name"] for r in results if selection_key(r)[0] == round(best_f1, 9)]
    if len(tied) > 1:
        print(f"Tie on F1-macro ({', '.join(tied)}): decided by ROC-AUC.")

    joblib.dump(best["model"], MODEL_PATH)
    meta = {
        "best_model": best["name"],
        "metrics": best["metrics"],
        "metrics_split": "validation",
        "mlflow_run_id": best["run_id"],
        "version": PROJECT_VERSION,
    }
    META_PATH.write_text(json.dumps(meta, indent=2) + "\n")

    loaded_model = joblib.load(MODEL_PATH)
    test_f1 = f1_score(y_test, loaded_model.predict(X_test), average="macro")
    print(f"\nSaved {MODEL_PATH.name} and {META_PATH.name} in {APP_DIR}")
    print(f"Winner on the untouched test set: f1_macro={test_f1:.4f}")

    registered = mlflow.register_model(best["model_uri"], REGISTERED_MODEL_NAME)
    print(f"Registered {REGISTERED_MODEL_NAME} version {registered.version}")

    print(f"\nBest model: {best['name']} (validation f1_macro={best_f1:.4f})")
    print(f"MLflow run ID: {best['run_id']}")


if __name__ == "__main__":
    main()
