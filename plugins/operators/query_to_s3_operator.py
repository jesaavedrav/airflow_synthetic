"""
Custom Operator to extract data from a SQL query and upload it as CSV to S3.
"""
import csv
import logging
from io import StringIO
from typing import Any, Dict, Optional, Sequence

from airflow.models import BaseOperator
from airflow.providers.amazon.aws.hooks.s3 import S3Hook
from airflow.hooks.base import BaseHook


class QueryToS3Operator(BaseOperator):
    """
    Executes a SQL query and uploads the results as a CSV file to S3.
    
    :param sql: SQL query to execute
    :param sql_conn_id: Airflow connection ID for the database
    :param s3_bucket: S3 bucket name
    :param s3_key: S3 key (path) for the CSV file
    :param aws_conn_id: Airflow connection ID for AWS (default: 'aws_default')
    :param csv_delimiter: CSV delimiter character (default: ',')
    :param csv_quotechar: CSV quote character (default: '"')
    :param include_headers: Whether to include column headers in CSV (default: True)
    :param replace: Whether to replace existing file in S3 (default: True)
    :param params: Query parameters to substitute
    """
    
    template_fields: Sequence[str] = ('sql', 's3_key', 's3_bucket')
    template_ext: Sequence[str] = ('.sql',)
    template_fields_renderers: Dict[str, str] = {'sql': 'sql'}
    ui_color = '#e08c8c'
    
    def __init__(
        self,
        *,
        sql: str,
        sql_conn_id: str,
        s3_bucket: str,
        s3_key: str,
        aws_conn_id: str = 'aws_default',
        csv_delimiter: str = ',',
        csv_quotechar: str = '"',
        include_headers: bool = True,
        replace: bool = True,
        params: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self.sql = sql
        self.sql_conn_id = sql_conn_id
        self.s3_bucket = s3_bucket
        self.s3_key = s3_key
        self.aws_conn_id = aws_conn_id
        self.csv_delimiter = csv_delimiter
        self.csv_quotechar = csv_quotechar
        self.include_headers = include_headers
        self.replace = replace
        self.params = params or {}
        
    def execute(self, context: Dict[str, Any]) -> str:
        """
        Execute the operator.
        
        :param context: Airflow context
        :return: S3 URI of the uploaded file
        """
        self.log.info(f"Executing SQL query on connection: {self.sql_conn_id}")
        self.log.info(f"Query: {self.sql}")
        
        # Get database connection and execute query
        db_hook = self._get_db_hook()
        records = db_hook.get_records(self.sql, parameters=self.params)
        
        if not records:
            self.log.warning("Query returned no records")
            return ""
        
        # Get column names
        column_names = self._get_column_names(db_hook)
        
        self.log.info(f"Query returned {len(records)} rows with {len(column_names)} columns")
        
        # Create CSV in memory
        csv_buffer = StringIO()
        csv_writer = csv.writer(
            csv_buffer,
            delimiter=self.csv_delimiter,
            quotechar=self.csv_quotechar,
            quoting=csv.QUOTE_MINIMAL
        )
        
        # Write headers if requested
        if self.include_headers and column_names:
            csv_writer.writerow(column_names)
        
        # Write data rows
        csv_writer.writerows(records)
        
        # Get CSV content
        csv_content = csv_buffer.getvalue()
        csv_buffer.close()
        
        # Upload to S3
        self.log.info(f"Uploading CSV to S3: s3://{self.s3_bucket}/{self.s3_key}")
        s3_hook = S3Hook(aws_conn_id=self.aws_conn_id)
        
        s3_hook.load_string(
            string_data=csv_content,
            key=self.s3_key,
            bucket_name=self.s3_bucket,
            replace=self.replace
        )
        
        s3_uri = f"s3://{self.s3_bucket}/{self.s3_key}"
        self.log.info(f"Successfully uploaded CSV to {s3_uri}")
        
        return s3_uri
    
    def _get_db_hook(self) -> BaseHook:
        """
        Get the appropriate database hook based on connection type.
        
        :return: Database hook instance
        """
        from airflow.hooks.base import BaseHook
        
        connection = BaseHook.get_connection(self.sql_conn_id)
        conn_type = connection.conn_type
        
        # Import the appropriate hook based on connection type
        if conn_type == 'postgres':
            from airflow.providers.postgres.hooks.postgres import PostgresHook
            return PostgresHook(postgres_conn_id=self.sql_conn_id)
        elif conn_type == 'mysql':
            from airflow.providers.mysql.hooks.mysql import MySqlHook
            return MySqlHook(mysql_conn_id=self.sql_conn_id)
        elif conn_type == 'mssql':
            from airflow.providers.microsoft.mssql.hooks.mssql import MsSqlHook
            return MsSqlHook(mssql_conn_id=self.sql_conn_id)
        elif conn_type == 'oracle':
            from airflow.providers.oracle.hooks.oracle import OracleHook
            return OracleHook(oracle_conn_id=self.sql_conn_id)
        elif conn_type == 'snowflake':
            from airflow.providers.snowflake.hooks.snowflake import SnowflakeHook
            return SnowflakeHook(snowflake_conn_id=self.sql_conn_id)
        else:
            # Generic SQL hook as fallback
            from airflow.providers.common.sql.hooks.sql import DbApiHook
            return DbApiHook(sql_conn_id=self.sql_conn_id)
    
    def _get_column_names(self, db_hook: BaseHook) -> list:
        """
        Get column names from the last executed query.
        
        :param db_hook: Database hook instance
        :return: List of column names
        """
        try:
            # Try to get column names from cursor description
            conn = db_hook.get_conn()
            cursor = conn.cursor()
            cursor.execute(self.sql, self.params)
            
            if cursor.description:
                column_names = [desc[0] for desc in cursor.description]
                cursor.close()
                return column_names
            
            cursor.close()
        except Exception as e:
            self.log.warning(f"Could not retrieve column names: {e}")
        
        return []
