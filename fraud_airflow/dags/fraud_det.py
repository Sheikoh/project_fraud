from airflow import DAG
# from airflow.operators.python import PythonOperator
from airflow.providers.standard.operators.python import PythonOperator
from datetime import datetime, timedelta
from io import StringIO
import mlflow.pyfunc
import pandas as pd
import requests
import psycopg2
from psycopg2.extras import execute_values
import os

# import great_expectations as gx
# from great_expectations.core import ExpectationSuite, ExpectationConfiguration
import signal

from airflow.models import Variable
# ── Config ────────────────────────────────────────────────────────────────────
API_URL        = "https://sdacelo-real-time-fraud-detection.hf.space/current-transactions"
MLFLOW_URI     = "https://sheyko-mlflow-server-ft34.hf.space/"
MODEL_NAME     = "fraud_proj"
MLFLOW_RUN_URI = f"models:/{MODEL_NAME}@challenger"
NEON_CONN = Variable.get("NEON_CONN")

default_args = {
    "owner": "airflow",
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

# ── Model schema (mirrors the MLflow model signature) ─────────────────────────
# Each entry: column_name -> (expected_pandas_dtype_kind, cast_target)
#   dtype_kind: 'i' = integer, 'f' = float, 'O' = object/string, 'M' = datetime
MODEL_SCHEMA = {
    "cc_num":       ("i", "int64"),
    "category":     ("O", "object"),
    "amt":          ("f", "float64"),
    "gender":       ("O", "object"),
    "city":         ("O", "object"),
    "state":        ("O", "object"),
    "zip":          ("i", "int64"),
    "lat":          ("f", "float64"),
    "long":         ("f", "float64"),
    "city_pop":     ("i", "int64"),
    "job":          ("O", "object"),
    "dob":          ("O", "object"),       # stored as string, model parses internally
    "trans_num":    ("O", "object"),
    "merch_lat":    ("f", "float64"),
    "merch_long":   ("f", "float64"),
    "current_time": ("M", "datetime64[ns]"),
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

def validate_schema(**context):

    import great_expectations as gx  # local import — intentional

    def _timeout_handler(signum, frame):
        raise TimeoutError("validate_schema hung — likely GX ephemeral context not closing")

    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(60)  # 60 second timeout

    try:
        """Validate fetched data against the model's expected schema using GX 1.x."""
        raw_json = context["ti"].xcom_pull(key="raw_data", task_ids="fetch_data")
        df = pd.read_json(StringIO(raw_json))
    
        # ── GX 1.x fluent API ─────────────────────────────────────────────────────
        ctx = gx.get_context(mode="ephemeral")
    
        # Data source + asset + batch
        ds    = ctx.data_sources.add_pandas("pandas_source")
        asset = ds.add_dataframe_asset("transactions")
        batch_def = asset.add_batch_definition_whole_dataframe("batch")
    
        # Suite
        suite = ctx.suites.add(gx.ExpectationSuite(name="fraud_model_input"))
    
        # ── Expectations ──────────────────────────────────────────────────────────
    
        # 1. All required columns must be present (extra columns tolerated)
        suite.add_expectation(
            gx.expectations.ExpectTableColumnsToMatchSet(
                column_set=[
                    "cc_num", "category", "amt", "gender", "city", "state",
                    "zip", "lat", "long", "city_pop", "job", "dob",
                    "trans_num", "merch_lat", "merch_long", "current_time",
                ],
                exact_match=False,
            )
        )
    
        # 2. Per-column type checks
        str_cols   = ["category", "gender", "city", "state", "job", "dob", "trans_num"]
        int_cols   = ["cc_num", "zip", "city_pop"]
        float_cols = ["amt", "lat", "long", "merch_lat", "merch_long"]
    
        for col in str_cols:
            suite.add_expectation(gx.expectations.ExpectColumnValuesToBeOfType(column=col, type_="str"))
        for col in int_cols:
            suite.add_expectation(gx.expectations.ExpectColumnValuesToBeOfType(column=col, type_="int"))
        for col in float_cols:
            suite.add_expectation(gx.expectations.ExpectColumnValuesToBeOfType(column=col, type_="float"))
    
        # current_time: just check it's not null (datetime parsing verified separately)
        suite.add_expectation(
            gx.expectations.ExpectColumnValuesToNotBeNull(column="current_time")
        )
    
        # 3. No column should be entirely null
        for col in str_cols + int_cols + float_cols:
            suite.add_expectation(gx.expectations.ExpectColumnValuesToNotBeNull(column=col))
    
        # ── Run ───────────────────────────────────────────────────────────────────
        validation_def = ctx.validation_definitions.add(
            gx.ValidationDefinition(name="fraud_input_validation", data=batch_def, suite=suite)
        )
        results = validation_def.run(batch_parameters={"dataframe": df})
    
        if not results.success:
            failed = [
                f"{r['expectation_type']} {r.get('kwargs', '')}"
                for r in results.to_json_dict()["results"]
                if not r["success"]
            ]
            raise ValueError(
                f"GX schema validation failed ({len(failed)} check(s)):\n  - "
                + "\n  - ".join(failed)
            )
    
        print(f"[GX OK] All expectations passed. Rows validated: {len(df)}.")
    finally:
        signal.alarm(0)

def load_model_and_infer(**context):
    """Pull data from XCom, load MLflow model, run inference."""
    # Load data
    raw_json = context["ti"].xcom_pull(key="raw_data", task_ids="fetch_data")
    df = pd.read_json(StringIO(raw_json))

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
    df = pd.read_json(StringIO(predictions_json))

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
    tags=["fraud", "mlflow", "neondb", "great_expectations"],
) as dag:

    fetch = PythonOperator(
        task_id="fetch_data",
        python_callable=fetch_data,
    )

    validate = PythonOperator(
        task_id="validate_data",
        python_callable=validate_schema
    )

    load_and_infer = PythonOperator(
        task_id="load_model_and_infer",
        python_callable=load_model_and_infer,
    )

    store_in_db = PythonOperator(
        task_id="store_in_neondb",
        python_callable=store_in_neondb,
    )

    fetch >> validate >> load_and_infer >> store_in_db