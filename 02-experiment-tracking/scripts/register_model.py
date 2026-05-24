import os
import pickle
import mlflow
import numpy as np
from pathlib import Path
from mlflow.tracking import MlflowClient
from mlflow.entities import ViewType
from sklearn.metrics import mean_squared_error

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT_DIR / "output"
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://0.0.0.0:5000")
HPO_EXPERIMENT_NAME = "random-forest-hyperopt"
BEST_MODEL_EXPERIMENT_NAME = "random-forest-best-models"
MODEL_ARTIFACT_PATH = "model"

mlflow.set_tracking_uri(str(TRACKING_URI))
client = MlflowClient(tracking_uri=str(TRACKING_URI))


def load_pickle(filename):
    filename = Path(filename)
    with open(filename, "rb") as f:
        return pickle.load(f)


def run_register_model(data_path: str = str(DEFAULT_DATA_PATH), top_n: int = 5):

    # ── Step 1: get top N runs from hpo experiment ──────────
    experiment = client.get_experiment_by_name(HPO_EXPERIMENT_NAME)
    if experiment is None:
        raise ValueError(f"Experiment '{HPO_EXPERIMENT_NAME}' does not exist. Run hpo.py first.")

    search_results = client.search_runs(
        experiment_ids=experiment.experiment_id,
        run_view_type=ViewType.ACTIVE_ONLY,
        max_results=max(50, top_n * 5),
        order_by=["metrics.rmse ASC"]
    )

    print(f"Found {len(search_results)} HPO runs in the experiment")

    valid_runs = []

    def run_has_model(run_id: str) -> bool:
        try:
            artifacts = client.list_artifacts(run_id, path=MODEL_ARTIFACT_PATH)
            if artifacts:
                return True
        except Exception:
            pass

        try:
            mlflow.sklearn.load_model(f"runs:/{run_id}/{MODEL_ARTIFACT_PATH}")
            return True
        except Exception:
            return False

    for run in search_results:
        if run_has_model(run.info.run_id):
            valid_runs.append(run)
            if len(valid_runs) >= top_n:
                break
        else:
            print(f"Run {run.info.run_id[:8]} has no model artifact — skipping")

    if not valid_runs:
        print("No runs with model artifacts found in the top search results.")
        print("Rerun hpo.py first, then run this script again.")
        return

    print(f"Evaluating {len(valid_runs)} valid runs with model artifacts")

    # ── Step 2: load test data ───────────────────────────────
    X_test, y_test = load_pickle(Path(data_path) / "test.pkl")

    best_rmse = float("inf")
    best_run  = None

    mlflow.set_experiment(BEST_MODEL_EXPERIMENT_NAME)

    for run in valid_runs:
        with mlflow.start_run():
            mlflow.set_tag("source_run_id", run.info.run_id)
            mlflow.log_params(run.data.params)

            model_uri = f"runs:/{run.info.run_id}/{MODEL_ARTIFACT_PATH}"
            try:
                model = mlflow.sklearn.load_model(model_uri)
            except Exception as exc:
                print(
                    f"Run {run.info.run_id[:8]} could not load model from {model_uri}: {exc}"
                )
                continue

            # Evaluate on test set
            y_pred = model.predict(X_test)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mlflow.log_metric("test_rmse", rmse)

            print(f"Run {run.info.run_id[:8]} — test RMSE: {rmse:.4f}")

            if rmse < best_rmse:
                best_rmse = rmse
                best_run  = run

    # ── Step 3: register best model ─────────────────────────
    if best_run is None:
        print("No runs with model artifacts found.")
        print("Rerun hpo.py first, then run this script again.")
        return

    print(f"\nBest test RMSE : {best_rmse:.4f}")
    print(f"Best run ID    : {best_run.info.run_id}")

    model_uri = f"runs:/{best_run.info.run_id}/{MODEL_ARTIFACT_PATH}"
    mlflow.register_model(
        model_uri=model_uri,
        name="green-taxi-duration-best"
    )
    print("Model registered as: green-taxi-duration-best ✅")


if __name__ == "__main__":
    run_register_model()