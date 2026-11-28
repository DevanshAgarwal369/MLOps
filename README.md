# MLOps — Tomorrow's Air Quality Prediction

## Project Details

- **Group ID:** G238
- **Problem ID:** MP004
- **Location:** Lucknow
- **Course:** SCSE3040 — MLOps

## Team Members

| Name | Enrollment Number |
|---|---|
| Devansh Agarwal | S24CSEU0867 |
| Hemant Kumar | S24CSEU0726 |
| Jalaj Bhatia | S24CSEU0679 |
| Mahak Soni | S24CSEU2741 |

## Objective

Predict the next day's PM2.5 concentration using
an end-to-end MLOps pipeline.

## Project Progress

- [x] Data Quality Analysis
- [x] Data Cleaning
- [x] DVC Data Versioning
- [x] Data Cleaning Tests
- [x] Model Training
- [x] MLflow Experiment Tracking
- [x] FastAPI
- [x] Docker
- [x] CI/CD
- [x] Kubernetes
- [x] Drift Monitoring and Retraining

## Cleaned Dataset

`data/processed/cleaned_train.csv`

## Data Cleaning Pipeline

`src/air_quality/cleaning.py`

## Dataset Management

Raw datasets are tracked using DVC and excluded from Git. The shared Google Drive DVC remote is configured as the default remote. Team members can restore the original datasets locally using `dvc pull`.
