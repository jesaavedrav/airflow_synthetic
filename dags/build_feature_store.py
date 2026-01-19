"""
DAG para construir y almacenar un feature store derivado de los datos de pacientes.
"""
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.empty import EmptyOperator
from operators.download_from_s3_operator import DownloadFromS3Operator
from operators.python_script_operator import PythonScriptOperator
from operators.local_to_s3_operator import LocalToS3Operator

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
    dag_id='build_heart_disease_feature_store',
    default_args=default_args,
    description='Construye features derivados y los publica en S3 para servir modelos de Heart Disease.',
    schedule='@daily',
    catchup=False,
    tags=['ml', 'feature_store', 'heart_disease'],
) as dag:
    start = EmptyOperator(task_id='start')

    local_raw_csv = '/tmp/patient_data_{{ ds }}.csv'
    local_features_csv = '/tmp/heart_disease_features_{{ ds }}.csv'
    local_metadata_json = '/tmp/heart_disease_feature_metadata_{{ ds }}.json'

    download_raw = DownloadFromS3Operator(
        task_id='download_raw_patient_data',
        s3_bucket='unir-patient-data',
        s3_key='exports/raw/patient_data_{{ ds }}.csv',
        local_path=local_raw_csv,
        aws_conn_id='s3_default_connection',
    )

    build_feature_store = PythonScriptOperator(
        task_id='build_feature_store',
        script_path='scripts/build_feature_store.py',
        script_args=[local_raw_csv, local_features_csv, local_metadata_json],
    )

    upload_feature_set = LocalToS3Operator(
        task_id='upload_feature_set',
        local_path=local_features_csv,
        s3_bucket='unir-patient-data',
        s3_key='exports/features/heart_disease_features_{{ ds }}.csv',
        aws_conn_id='s3_default_connection',
    )

    upload_metadata = LocalToS3Operator(
        task_id='upload_feature_metadata',
        local_path=local_metadata_json,
        s3_bucket='unir-patient-data',
        s3_key='exports/features/metadata/heart_disease_feature_metadata_{{ ds }}.json',
        aws_conn_id='s3_default_connection',
    )

    end = EmptyOperator(task_id='end')

    start >> download_raw >> build_feature_store >> [upload_feature_set, upload_metadata] >> end

