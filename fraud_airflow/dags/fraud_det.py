from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
import mlflow.pyfunc
import pandas as pd
import requests
import psycopg2
from psycopg2.extras import execute_values
import os

# ── Config ────────────────────────────────────────────────────────────────────
API_URL        = "https://sdacelo-real-time-fraud-detection.hf.space/current-transactions"
MLFLOW_URI     = "https://sheyko-mlflow-server-ft34.hf.space/"
MODEL_NAME     = "fraud_proj"
MLFLOW_RUN_URI = f"models:/{MODEL_NAME}@challenger"
NEON_CONN      = "postgresql://neondb_owner:npg_UA5vM0eJtpyG@ep-snowy-truth-aq6ke15o-pooler.c-8.us-east-1.aws.neon.tech/neondb?sslmode=require&channel_binding=require"

default_args = {
    "owner": "airflow",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

# ── Tasks ─────────────────────────────────────────────────────────────────────

def fetch_data(**context):
    """Fetch transactions from REST API and push to XCom."""
    response = requests.get(API_URL, timeout=30)
    response.raise_for_status()
    data = pd.read_json(response.json(), orient='split')
    # data = response.json()  # adjust if your API returns differently
    # df = pd.DataFrame(data)
    context["ti"].xcom_push(key="raw_data", value=data.to_json())


def load_model_and_infer(**context):
    """Pull data from XCom, load MLflow model, run inference."""
    # Load data
    raw_json = context["ti"].xcom_pull(key="raw_data", task_ids="fetch_data")
    df = pd.read_json(raw_json)

    # Load model from remote MLflow
    mlflow.set_tracking_uri(MLFLOW_URI)
    logged_model = f"models:/{MODEL_NAME}@challenger"
    model = mlflow.pyfunc.load_model(MLFLOW_RUN_URI)

    # Infer
    predictions = model.predict(df)
    df["is_fraud_predicted"] = predictions

    context["ti"].xcom_push(key="predictions", value=df.to_json())


def store_in_neondb(**context):
    """Pull predictions from XCom and insert into NeonDB."""
    predictions_json = context["ti"].xcom_pull(key="predictions", task_ids="load_model_and_infer")
    df = pd.read_json(predictions_json)

    conn = psycopg2.connect(NEON_CONN)
    cursor = conn.cursor()

    # Create table if it doesn't exist
    dtype_map = {
        "int64":   "BIGINT",
        "float64": "DOUBLE PRECISION",
        "bool":    "BOOLEAN",
        "object":  "TEXT",
        "datetime64[ns]": "TIMESTAMP",
    }
    col_definitions = ", ".join(
        f'"{col}" {dtype_map.get(str(df[col].dtype), "TEXT")}'
        for col in df.columns
    )
    cursor.execute(f"""
        CREATE TABLE IF NOT EXISTS fraud_predictions (
            id SERIAL PRIMARY KEY,
            {col_definitions},
            predicted_at TIMESTAMP DEFAULT NOW()
        )
    """)

    # Insert predictions
    cols = ', '.join(f'"{col}"' for col in df.columns)
    execute_values(
        cursor,
        f'INSERT INTO fraud_predictions ({cols}) VALUES %s',
        df.values.tolist()   # all rows, all columns
    )


    conn.commit()
    cursor.close()
    conn.close()


# ── DAG ───────────────────────────────────────────────────────────────────────

with DAG(
    dag_id="fraud_detection_pipeline",
    default_args=default_args,
    description="Fetch → Infer → Store fraud predictions",
    schedule="@hourly",          # adjust to your needs
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=["fraud", "mlflow", "neondb"],
) as dag:

    t1 = PythonOperator(
        task_id="fetch_data",
        python_callable=fetch_data,
    )

    t2 = PythonOperator(
        task_id="load_model_and_infer",
        python_callable=load_model_and_infer,
    )

    t3 = PythonOperator(
        task_id="store_in_neondb",
        python_callable=store_in_neondb,
    )

    t1 >> t2 >> t3