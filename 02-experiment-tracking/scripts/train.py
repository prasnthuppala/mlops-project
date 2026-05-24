import os
import pickle
import mlflow
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = ROOT_DIR / "output"
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://0.0.0.0:5000")

mlflow.set_tracking_uri(str(TRACKING_URI))
mlflow.set_experiment("nyc-taxi-experiment")

def load_pickle(filename: str):
    with open(filename, "rb") as f_in:
        return pickle.load(f_in)

def run_train(data_path: str = str(DEFAULT_DATA_PATH)):
    data_path = Path(data_path)

    X_train, y_train = load_pickle(data_path / "train.pkl")
    X_val, y_val     = load_pickle(data_path / "val.pkl")

    # ✅ This is all you need to add for Q3
    with mlflow.start_run():
        mlflow.autolog()

        rf = RandomForestRegressor(max_depth=10, random_state=0)
        rf.fit(X_train, y_train)

        y_pred = rf.predict(X_val)
        rmse = np.sqrt(mean_squared_error(y_val, y_pred))
        print(f"RMSE: {rmse}")

if __name__ == "__main__":
    run_train()