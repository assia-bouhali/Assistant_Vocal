"""Ré-entraînement du modèle d'intention (3A), une fois par semaine."""
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

from spark_utils import exec_spark

DATA = "/opt/spark-data/processed"
ARGS = [
    "--extra-train", f"{DATA}/massive_train.parquet,{DATA}/massive_validation.parquet",
    "--test-fraction", "1.0",
]

with DAG(
    dag_id="isse14_ml_hebdo",
    start_date=datetime(2026, 1, 1),
    schedule="@weekly",
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=5)},
    tags=["isse14"],
) as dag:
    PythonOperator(task_id="ml_train", python_callable=exec_spark,
                   op_kwargs={"job": "train_intent_classifier.py", "args": ARGS})
