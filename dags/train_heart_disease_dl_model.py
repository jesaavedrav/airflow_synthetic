"""
DAG to train a deep learning model to predict HEART_DISEASE from patient data CSV in S3 and upload the model to S3.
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
    'train_heart_disease_dl_model',
    default_args=default_args,
    description='Train a deep learning model to predict HEART_DISEASE and upload to S3',
    schedule=None,  # Manual trigger
    catchup=False,
    tags=['ml', 'heart_disease', 'deep_learning', 'model'],
) as dag:
    start = EmptyOperator(task_id='start')

    local_features_path = '/tmp/heart_disease_features_dl_{{ ds }}.csv'
    local_dl_model_path = '/tmp/heart_disease_dl_model_{{ ds }}.h5'
    local_preprocessor_path = '/tmp/heart_disease_dl_preprocessor_{{ ds }}.pkl'
    local_eval_raw_csv_path = '/tmp/heart_disease_original_dl_raw_{{ ds }}.csv'
    local_eval_features_path = '/tmp/heart_disease_original_dl_features_{{ ds }}.csv'
    local_eval_metadata_path = '/tmp/heart_disease_original_dl_metadata_{{ ds }}.json'
    local_metrics_path = '/tmp/heart_disease_dl_eval_metrics_{{ ds }}.json'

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

    train_dl_model = PythonScriptOperator(
        task_id='train_heart_disease_dl_model',
        script_path='scripts/train_heart_disease_dl_model.py',
        script_args=[local_features_path, local_dl_model_path, local_preprocessor_path],
    )

    evaluate_dl_model = PythonScriptOperator(
        task_id='evaluate_heart_disease_dl_model',
        script_path='scripts/evaluate_heart_disease_dl_model.py',
        script_args=[
            local_dl_model_path,
            local_preprocessor_path,
            local_eval_features_path,
            local_metrics_path,
        ],
    )

    upload_dl_model = LocalToS3Operator(
        task_id='upload_dl_model',
        local_path=local_dl_model_path,
        s3_bucket='unir-patient-data',
        s3_key='exports/models/heart_disease_dl_model_{{ ds }}.h5',
        aws_conn_id='s3_default_connection',
    )

    end = EmptyOperator(task_id='end')

    start >> [download_feature_set, download_eval_csv]
    download_eval_csv >> build_eval_feature_store
    download_feature_set >> train_dl_model
    [train_dl_model, build_eval_feature_store] >> evaluate_dl_model
    evaluate_dl_model >> upload_dl_model >> end
