from airflow.providers.amazon.aws.hooks.s3 import S3Hook
from operators.download_from_s3_operator import DownloadFromS3Operator

class LocalToS3Operator(DownloadFromS3Operator):
    """
    Operator to upload a local file to S3.
    Inherits from DownloadFromS3Operator for consistency in interface.
    """
    def __init__(self, *, local_path: str, s3_bucket: str, s3_key: str, aws_conn_id: str = 'aws_default', **kwargs):
        super().__init__(s3_bucket=s3_bucket, s3_key=s3_key, local_path=local_path, aws_conn_id=aws_conn_id, **kwargs)

    def execute(self, context):
        s3_hook = S3Hook(aws_conn_id=self.aws_conn_id)
        s3_hook.load_file(
            filename=self.local_path,
            key=self.s3_key,
            bucket_name=self.s3_bucket,
            replace=True
        )
        return f's3://{self.s3_bucket}/{self.s3_key}'
