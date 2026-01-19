"""
Operator to download a file from S3 to a local path.
"""
from airflow.models import BaseOperator
from airflow.providers.amazon.aws.hooks.s3 import S3Hook
from typing import Any, Dict
import os

class DownloadFromS3Operator(BaseOperator):
    """
    Downloads a file from S3 to a local path.

    :param s3_bucket: S3 bucket name
    :param s3_key: S3 key (path) for the file
    :param local_path: Local path to save the file (will be a file, not a directory)
    :param aws_conn_id: Airflow connection ID for AWS (default: 'aws_default')
    """
    template_fields = ('s3_key', 's3_bucket', 'local_path')
    ui_color = '#b0c4de'

    def __init__(
        self,
        *,
        s3_bucket: str,
        s3_key: str,
        local_path: str,
        aws_conn_id: str = 'aws_default',
        **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self.s3_bucket = s3_bucket
        self.s3_key = s3_key
        self.local_path = local_path
        self.aws_conn_id = aws_conn_id

    def execute(self, context: Dict[str, Any]) -> str:
        self.log.info(f"Downloading s3://{self.s3_bucket}/{self.s3_key} to {self.local_path}")
        s3_hook = S3Hook(aws_conn_id=self.aws_conn_id)
        # Clean up any file or directory at the target path
        if os.path.exists(self.local_path):
            import shutil
            if os.path.isdir(self.local_path):
                shutil.rmtree(self.local_path)
            else:
                os.remove(self.local_path)
        os.makedirs(os.path.dirname(self.local_path), exist_ok=True)
        # Descarga robusta usando boto3 directamente
        s3_client = s3_hook.get_conn()
        bucket = self.s3_bucket
        key = self.s3_key
        self.log.info(f"Downloading from S3 bucket={bucket}, key={key} to {self.local_path} using boto3")
        s3_client.download_file(Bucket=bucket, Key=key, Filename=self.local_path)
        # After download, ensure the path is a file
        if not os.path.isfile(self.local_path):
            raise RuntimeError(f"Download failed: {self.local_path} is not a file after S3 download.")
        return self.local_path
