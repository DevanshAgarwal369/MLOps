"""
Model training and tracking script for Group G238, Problem MP004.
Air Quality Lucknow PM2.5 Prediction.
"""

import hashlib
import os
from pathlib import Path
import re

import joblib
import mlflow
from mlflow import MlflowClient
from mlflow.models.signature import infer_signature
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_params(params_path: Path) -> dict:
    with open(params_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )


def update_findings_yaml(
    findings_path: Path,
    experiment_name: str,
    best_run_id: str,
    registered_model_name: str,
    champion_version: int,
) -> None:
    content = findings_path.read_text(encoding="utf-8")
    tracking_block = (
        f"tracking:\n"
        f"  experiment_name: {experiment_name}\n"
        f"  best_run_id: {best_run_id}\n"
        f"  registered_model_name: {registered_model_name}\n"
        f"  champion_version: {champion_version}"
    )

    pattern = r"tracking:\s*\n\s*experiment_name:[^\n]*\n\s*best_run_id:[^\n]*\n\s*registered_model_name:[^\n]*\n\s*champion_version:[^\n]*"
    if re.search(pattern, content):
        new_content = re.sub(pattern, tracking_block, content)
    else:
        data = yaml.safe_load(content) or {}
        if "tracking" not in data or data["tracking"] is None:
            data["tracking"] = {}
        data["tracking"]["experiment_name"] = experiment_name
        data["tracking"]["best_run_id"] = best_run_id
        data["tracking"]["registered_model_name"] = registered_model_name
        data["tracking"]["champion_version"] = champion_version
        new_content = yaml.safe_dump(data, sort_keys=False, default_flow_style=False)

    findings_path.write_text(new_content, encoding="utf-8")
    print(f"Updated {findings_path} with tracking results.")


def main():
    os.chdir(ROOT)

    params_path = ROOT / "params.yaml"
    params = load_params(params_path)
    print(f"Loaded params from {params_path}")

    # Compute raw train SHA256
    raw_train_path = ROOT / params["data"]["raw_train_path"]
    data_sha256 = compute_sha256(raw_train_path)
    print(f"Computed SHA256 for {raw_train_path}: {data_sha256}")

    # Setup MLflow
    tracking_uri = params["mlflow"]["tracking_uri"]
    mlflow.set_tracking_uri(tracking_uri)
    experiment_name = params["mlflow"]["experiment_name"]
    mlflow.set_experiment(experiment_name)
    print(f"Connected to MLflow tracking URI: {tracking_uri}, Experiment: {experiment_name}")

    # Load data
    cleaned_train_path = ROOT / params["data"]["cleaned_train_path"]
    if not cleaned_train_path.exists():
        print(f"Cleaned data not found. Cleaning from raw data...")
        from air_quality.cleaning import clean_data

        raw_df = pd.read_csv(raw_train_path)
        cleaned_df = clean_data(raw_df)
        cleaned_train_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned_df.to_csv(cleaned_train_path, index=False)

    df = pd.read_csv(cleaned_train_path)
    numeric_features = params["features"]["numeric"]
    categorical_features = params["features"]["categorical"]
    target_col = params["features"]["target"]

    X = df[numeric_features + categorical_features]
    y = df[target_col]

    test_size = params["training"].get("test_size", 0.2)
    random_state = params["training"].get("random_state", 42)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    models_config = {
        "Ridge": {
            "model_cls": Ridge,
            "params": params.get("models", {}).get("ridge", {"alpha": 1.0}),
        },
        "RandomForestRegressor": {
            "model_cls": RandomForestRegressor,
            "params": params.get("models", {}).get(
                "random_forest", {"n_estimators": 100, "random_state": 42}
            ),
        },
        "GradientBoostingRegressor": {
            "model_cls": GradientBoostingRegressor,
            "params": params.get("models", {}).get(
                "gradient_boosting", {"n_estimators": 100, "random_state": 42}
            ),
        },
    }

    runs_info = []

    for name, config in models_config.items():
        print(f"\n--- Training candidate model: {name} ---")
        model_instance = config["model_cls"](**config["params"])

        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                ("regressor", model_instance),
            ]
        )

        with mlflow.start_run(run_name=name) as run:
            run_id = run.info.run_id

            # Log SHA256 of train.csv and hyperparameters
            mlflow.log_param("data_sha256", data_sha256)
            mlflow.log_param("model_name", name)
            for p_key, p_val in config["params"].items():
                mlflow.log_param(p_key, p_val)

            # Fit pipeline
            pipeline.fit(X_train, y_train)

            # Predict on validation set
            y_pred = pipeline.predict(X_val)
            mae = mean_absolute_error(y_val, y_pred)

            # Log MAE metric
            mlflow.log_metric("mae", float(mae))
            print(f"Logged run {run_id} ({name}) with MAE: {mae:.4f}")

            # Infer signature and log model artifact
            signature = infer_signature(X_val, y_pred)
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                signature=signature,
                serialization_format="cloudpickle",
            )

            runs_info.append(
                {
                    "model_name": name,
                    "run_id": run_id,
                    "mae": mae,
                    "pipeline": pipeline,
                }
            )

    # Select model with lowest MAE
    best_candidate = min(runs_info, key=lambda x: x["mae"])
    best_run_id = best_candidate["run_id"]
    best_pipeline = best_candidate["pipeline"]
    registered_model_name = params["mlflow"]["registered_model_name"]
    model_alias = params["mlflow"].get("model_alias", "champion")

    print(
        f"\nSelected best model: {best_candidate['model_name']} with MAE: {best_candidate['mae']:.4f} (run_id: {best_run_id})"
    )

    # Register model in MLflow Registry
    client = MlflowClient()
    model_uri = f"runs:/{best_run_id}/model"
    model_version = mlflow.register_model(
        model_uri=model_uri,
        name=registered_model_name,
    )
    version_str = str(model_version.version)
    print(f"Registered model '{registered_model_name}' as version {version_str}")

    # Set alias @champion
    client.set_registered_model_alias(
        name=registered_model_name,
        alias=model_alias,
        version=version_str,
    )
    print(f"Set alias '@{model_alias}' on '{registered_model_name}' version {version_str}")

    # Save trained pipeline to models/model.joblib
    model_output_path = ROOT / params["data"]["model_output_path"]
    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_output_path)
    print(f"Saved trained pipeline to {model_output_path}")

    # Preprocess holdout features and generate predictions
    holdout_path = ROOT / params["data"]["holdout_features_path"]
    holdout_df = pd.read_csv(holdout_path)

    holdout_clean = holdout_df.copy()
    if "day_type" in holdout_clean.columns:
        holdout_clean["day_type"] = holdout_clean["day_type"].astype(str).str.strip().str.lower()
    if "station_zone" in holdout_clean.columns:
        holdout_clean["station_zone"] = holdout_clean["station_zone"].astype(str).str.strip()

    X_holdout = holdout_clean[numeric_features + categorical_features]
    holdout_preds = best_pipeline.predict(X_holdout)

    pred_output_path = ROOT / params["data"]["holdout_predictions_path"]
    pred_output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_df = pd.DataFrame(
        {
            "record_id": holdout_df["record_id"],
            "prediction": holdout_preds,
        }
    )
    predictions_df.to_csv(pred_output_path, index=False)
    print(f"Saved {len(predictions_df)} holdout predictions to {pred_output_path}")

    # Update reports/findings.yaml
    findings_path = ROOT / params["data"]["findings_path"]
    update_findings_yaml(
        findings_path=findings_path,
        experiment_name=experiment_name,
        best_run_id=best_run_id,
        registered_model_name=registered_model_name,
        champion_version=int(model_version.version),
    )

    print("\nTraining and Model Lead tasks completed successfully.")


if __name__ == "__main__":
    main()

