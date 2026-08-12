import subprocess
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator

# Use virtual environment python executable
VENV_PYTHON = "/mnt/c/Users/HP/OneDrive/Documents/HEALTH_CARE/.venv/bin/python"

# Full path to your project's src directory
SRC_DIR = "/mnt/c/Users/HP/OneDrive/Documents/HEALTH_CARE/src"

def run_script(script_name):
    script_path = f"{SRC_DIR}/{script_name}"
    result = subprocess.run(
        [VENV_PYTHON, script_path],
        capture_output=True,   # collect stdout and stderr
        text=True              # decode output as text
    )
    # Push script output into Airflow logs
    print(result.stdout)
    print(result.stderr)
    result.check_returncode()  

default_args = {
    "owner": "lalitha",
    "retries": 2,
    "retry_delay": timedelta(minutes=5)
}

with DAG(
    dag_id="rag_pipeline",
    default_args=default_args,
    start_date=datetime(2026, 8, 8),
    schedule_interval="@daily",
    catchup=False,
    description="Healthcare RAG pipeline orchestration"
) as dag:

    load_docs = PythonOperator(
        task_id="load_docs",
        python_callable=lambda: run_script("load.py")
    )

    embed_docs = PythonOperator(
        task_id="embed_docs",
        python_callable=lambda: run_script("embed.py")
    )

    query_model = PythonOperator(
        task_id="query_model",
        python_callable=lambda: run_script("query.py")
    )

    deploy_app = PythonOperator(
        task_id="deploy_app",
        python_callable=lambda: run_script("app.py")
    )

    load_docs >> embed_docs >> query_model >> deploy_app