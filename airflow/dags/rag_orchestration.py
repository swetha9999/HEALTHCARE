import subprocess
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator

# Use the RAG virtual environment - NOT .venv, and NOT venv-airflow.
# This is where langchain / torch / transformers / faiss are actually installed.
VENV_PYTHON = "/mnt/c/Users/HP/OneDrive/Documents/HEALTH_CARE/src/venv-rag/bin/python"

# Full path to your project's src directory
SRC_DIR = "/mnt/c/Users/HP/OneDrive/Documents/HEALTH_CARE/src"

def run_script(script_name):
    script_path = f"{SRC_DIR}/{script_name}"
    subprocess.run([VENV_PYTHON, script_path], check=True, cwd=SRC_DIR)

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
    description="Healthcare RAG pipeline orchestration - keeps the FAISS index fresh",
) as dag:

    load_docs = PythonOperator(
        task_id="load_docs",
        python_callable=lambda: run_script("load.py"),
    )

    embed_docs = PythonOperator(
        task_id="embed_docs",
        python_callable=lambda: run_script("embed.py"),
    )

    # NOTE: query_model and deploy_app were removed from this DAG on purpose:
    #   - query.py uses input(), which blocks forever with no terminal attached
    #     in Airflow's task runner -> the task would hang indefinitely.
    #   - app.py runs a live FastAPI/uvicorn server that never exits -> it's a
    #     persistent service, not a batch step, and would also hang forever
    #     and block this DAG run permanently.
    # Run app.py separately and keep it running continuously (see chat for how) -
    # it reads faiss_index fresh from disk each time it (re)starts, so it will
    # pick up whatever embed_docs produces here once you restart it.

    load_docs >> embed_docs