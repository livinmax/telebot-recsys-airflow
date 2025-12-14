from __future__ import annotations
import pendulum
from airflow.models.dag import DAG
from airflow.operators.bash import BashOperator
import os

# Настройки для Docker
DOCKER_IMAGE_NAME = 'service_db_api:latest'
HOST_MODELS_PATH = '--- PATH TO MODEL ---'
DOCKER_NETWORK = 'deploy_default'
POSTGRES_USER = os.environ['POSTGRES_USER'] 
POSTGRES_PASSWORD = os.environ['POSTGRES_PASSWORD']
POSTGRES_DB = os.environ['POSTGRES_DB']

with DAG(
        dag_id="update_redis_cache_pipeline",
        start_date=pendulum.datetime(2023, 11, 1, tz="UTC"),
        schedule=None,
        catchup=False,
        tags=["recommendation", "redis", "etl"]) as dag:

    start_task = BashOperator(
        task_id='start_pipeline',
        bash_command='echo "Starting Redis Cache Update Pipeline..."')

    update_redis_task = BashOperator(
        task_id='run_redis_update_service',
        bash_command=f"""
            docker run --rm \\
            --network {DOCKER_NETWORK} \\
            -v {HOST_MODELS_PATH}:/app/models \\
            -e REDIS_HOST=redis_cache \\
            -e POSTGRES_HOST=postgres_db \\
            -e POSTGRES_USER={POSTGRES_USER} \\
            -e POSTGRES_PASSWORD={POSTGRES_PASSWORD} \\
            -e POSTGRES_DB={POSTGRES_DB} \\
            {DOCKER_IMAGE_NAME} \\
            python service_db_api.py
        """)

    finish_task = BashOperator(
        task_id='finish_pipeline',
        bash_command='echo "Redis Cache Update Pipeline finished successfully."')

    start_task >> update_redis_task >> finish_task