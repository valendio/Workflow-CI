"""Entrypoint MLflow Project untuk retraining otomatis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="breast_cancer_preprocessing/breast_cancer_preprocessed.csv")
    parser.add_argument("--c", type=float, default=1.0)
    args = parser.parse_args()

    data = pd.read_csv(HERE / args.data)
    X = data.drop(columns="diagnosis")
    y = data["diagnosis"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(C=args.c, max_iter=3000, solver="liblinear", random_state=42),
            ),
        ]
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1_score": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, prob),
    }
    with mlflow.start_run(run_name="ci-retraining") as run:
        mlflow.log_param("classifier__C", args.c)
        mlflow.log_param("dataset_rows", len(data))
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            signature=infer_signature(X_train, model.predict(X_train)),
            input_example=X_train.head(3),
        )
        (HERE.parent / "latest_run_id.txt").write_text(run.info.run_id)
        print(json.dumps({"run_id": run.info.run_id, **metrics}, indent=2))


if __name__ == "__main__":
    main()
