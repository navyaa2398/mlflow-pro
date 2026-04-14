"""Airflow DAG: preprocess → train → evaluate → (conditionally) deploy."""
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator

default_args = {
    "owner": "ml-team",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": True,
}

with DAG(
    dag_id="mlflow_pro_training",
    default_args=default_args,
    schedule_interval="0 2 * * 1",  # Every Monday 2am
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["ml", "training"],
) as dag:

    preprocess = BashOperator(
        task_id="preprocess",
        bash_command="python pipelines/train/preprocess.py --input data/raw.csv --output data/processed",
    )

    train = BashOperator(
        task_id="train",
        bash_command="python pipelines/train/train.py --n-estimators 200 --max-depth 4",
    )

    evaluate = BashOperator(
        task_id="evaluate",
        bash_command="python pipelines/evaluate/evaluate.py",
    )

    deploy = BashOperator(
        task_id="deploy",
        bash_command="python pipelines/deploy/deploy.py",
    )

    preprocess >> train >> evaluate >> deploy
