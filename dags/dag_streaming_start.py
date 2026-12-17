"""Démarre le job de streaming (3B) en arrière-plan. Lancement manuel."""
from datetime import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator

from spark_utils import exec_spark

with DAG(
    dag_id="isse14_streaming_start",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    tags=["isse14"],
) as dag:
    PythonOperator(task_id="start_streaming", python_callable=exec_spark,
                   op_kwargs={"job": "streaming.py", "detach": True})
