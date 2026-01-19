# Renombrado: este archivo es el DAG para extraer datos de pacientes a S3
# El contenido es idéntico al original, solo cambia el nombre del archivo y el dag_id

from datetime import datetime, timedelta
from pathlib import Path
from airflow import DAG
from airflow.operators.empty import EmptyOperator
from operators.query_to_s3_operator import QueryToS3Operator
from operators.python_script_operator import PythonScriptOperator
from operators.download_from_s3_operator import DownloadFromS3Operator
from operators.local_to_s3_operator import LocalToS3Operator

SQL_DIR = Path(__file__).parent / 'sql'

def load_sql(filename):
    with open(SQL_DIR / filename, 'r') as f:
        return f.read()

default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

with DAG(
    'query_to_s3_patient_data',
    default_args=default_args,
    description='Extract patient data from SQL query and upload to S3 as CSV',
    schedule='@daily',
    catchup=False,
    tags=['patient_data', 's3', 'etl'],
) as dag:
    start = EmptyOperator(task_id='start')
    extract_patient_data = QueryToS3Operator(
        task_id='extract_patient_data',
        sql=load_sql('extract_patient_data.sql'),
        sql_conn_id='snowflake_default_connection',
        s3_bucket='unir-patient-data',
        s3_key='exports/raw/patient_data_{{ ds }}.csv',
        aws_conn_id='s3_default_connection',
        include_headers=True,
        replace=True,
    )
    local_csv_path = '/tmp/patient_data_{{ ds }}.csv'
    local_json_path = '/tmp/patient_data_stats_{{ ds }}.json'
    download_csv = DownloadFromS3Operator(
        task_id='download_csv',
        s3_bucket='unir-patient-data',
        s3_key='exports/raw/patient_data_{{ ds }}.csv',
        local_path=local_csv_path,
        aws_conn_id='s3_default_connection',
    )
    compute_stats = PythonScriptOperator(
        task_id='compute_stats',
        script_path='scripts/compute_descriptive_stats.py',
        script_args=[local_csv_path, local_json_path],
    )
    upload_stats = LocalToS3Operator(
        task_id='upload_stats',
        local_path=local_json_path,
        s3_bucket='unir-patient-data',
        s3_key='exports/metrics/patient_data_stats_{{ ds }}.json',
        aws_conn_id='s3_default_connection',
    )
    end = EmptyOperator(task_id='end')
    start >> extract_patient_data >> download_csv >> compute_stats >> upload_stats >> end
