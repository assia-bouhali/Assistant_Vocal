"""Pipeline batch : Bronze -> Silver -> Gold, toutes les 15 minutes."""
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

from spark_utils import exec_spark

with DAG(
    dag_id="isse14_pipeline",
    start_date=datetime(2026, 1, 1),
    schedule="*/15 * * * *",
    catchup=False,
    max_active_runs=1,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=2)},
    tags=["isse14"],
) as dag:
    bronze = PythonOperator(task_id="bronze", python_callable=exec_spark, op_kwargs={"job": "bronze.py"})
    silver = PythonOperator(task_id="silver", python_callable=exec_spark, op_kwargs={"job": "silver.py"})
    gold = PythonOperator(task_id="gold", python_callable=exec_spark, op_kwargs={"job": "gold.py"})

    bronze >> silver >> gold
