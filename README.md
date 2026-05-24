# mlops-project
mlops project to train model and deploy

## Running MLflow and the experiment scripts

1. Start the MLflow tracking server from the experiment-tracking folder.

```bash
cd /workspaces/mlops-project/02-experiment-tracking
./start_mlflow.sh
```

If you prefer not to use the helper script, start the server exactly like this:

```bash
cd /workspaces/mlops-project/02-experiment-tracking
mlflow server --backend-store-uri sqlite:///$(pwd)/mlflow.db --default-artifact-root file://$(pwd)/artifacts --serve-artifacts --artifacts-destination ./mlartifacts --host 0.0.0.0 --port 5000
```

> Important: In MLflow 3, use `--serve-artifacts` and a separate `--artifacts-destination` for local artifact serving. This lets MLflow resolve `mlflow-artifacts:/` URIs and make run artifacts visible.

2. Run HPO to create experiment runs and store the model artifact:

```bash
cd /workspaces/mlops-project/02-experiment-tracking
python3 scripts/hpo.py --data_path ./output --num_trials 15
```

3. Register the best model from the HPO experiment:

```bash
cd /workspaces/mlops-project/02-experiment-tracking
python3 scripts/register_model.py --data_path ./output --top_n 5
```

If you need to override the MLflow tracking URI, set `MLFLOW_TRACKING_URI` before running the scripts.

> Use the existing `random-forest-hyperopt` experiment for HPO and model registration.
