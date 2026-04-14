"""Airflow DAG: triggered by drift detector — runs full retraining pipeline."""
from datetime import datetime
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator

with DAG(
    dag_id="mlflow_pro_retraining",
    schedule_interval=None,  # Triggered externally by drift_detector
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["ml", "retraining"],
) as dag:

    trigger_training = TriggerDagRunOperator(
        task_id="trigger_training",
        trigger_dag_id="mlflow_pro_training",
        wait_for_completion=True,
    )

    notify = BashOperator(
        task_id="notify",
        bash_command="echo Retraining triggered by drift detection complete",
    )

    trigger_training >> notify
