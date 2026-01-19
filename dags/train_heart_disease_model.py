"""
DAG to train a model to predict HEART_DISEASE from patient data CSV in S3 and upload the model to S3.
"""
from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.empty import EmptyOperator
from operators.python_script_operator import PythonScriptOperator
from operators.download_from_s3_operator import DownloadFromS3Operator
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
    dag_id='train_heart_disease_rf_model',
    default_args=default_args,
    description='Train a RandomForest model to predict HEART_DISEASE and upload to S3',
    schedule=None,  # Manual trigger
    catchup=False,
    tags=['ml', 'heart_disease', 'random_forest', 'model'],
) as dag:
    start = EmptyOperator(task_id='start')

    local_features_path = '/tmp/heart_disease_features_{{ ds }}.csv'
    local_model_path = '/tmp/heart_disease_rf_model_{{ ds }}.pkl'
    local_eval_raw_csv_path = '/tmp/heart_disease_original_rf_raw_{{ ds }}.csv'
    local_eval_features_path = '/tmp/heart_disease_original_rf_features_{{ ds }}.csv'
    local_eval_metadata_path = '/tmp/heart_disease_original_rf_metadata_{{ ds }}.json'
    local_metrics_path = '/tmp/heart_disease_rf_eval_metrics_{{ ds }}.json'

    download_feature_set = DownloadFromS3Operator(
        task_id='download_feature_set',
        s3_bucket='unir-patient-data',
        s3_key='exports/features/heart_disease_features_{{ ds }}.csv',
        local_path=local_features_path,
        aws_conn_id='s3_default_connection',
    )

    download_eval_csv = DownloadFromS3Operator(
        task_id='download_eval_csv',
        s3_bucket='unir-patient-data',
        s3_key='base/heart_disease_original.csv',
        local_path=local_eval_raw_csv_path,
        aws_conn_id='s3_default_connection',
    )

    build_eval_feature_store = PythonScriptOperator(
        task_id='build_eval_feature_store',
        script_path='scripts/build_feature_store.py',
        script_args=[local_eval_raw_csv_path, local_eval_features_path, local_eval_metadata_path],
    )

    train_rf_model = PythonScriptOperator(
        task_id='train_heart_disease_rf_model',
        script_path='scripts/train_heart_disease_model.py',
        script_args=[local_features_path, local_model_path],
    )

    evaluate_rf_model = PythonScriptOperator(
        task_id='evaluate_heart_disease_rf_model',
        script_path='scripts/evaluate_heart_disease_rf_model.py',
        script_args=[local_model_path, local_eval_features_path, local_metrics_path],
    )

    upload_model = LocalToS3Operator(
        task_id='upload_rf_model',
        local_path=local_model_path,
        s3_bucket='unir-patient-data',
        s3_key='exports/models/heart_disease_rf_model_{{ ds }}.pkl',
        aws_conn_id='s3_default_connection',
    )

    end = EmptyOperator(task_id='end')

    start >> [download_feature_set, download_eval_csv]
    download_eval_csv >> build_eval_feature_store
    download_feature_set >> train_rf_model
    [train_rf_model, build_eval_feature_store] >> evaluate_rf_model
    evaluate_rf_model >> upload_model >> end
