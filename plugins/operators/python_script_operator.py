"""
Operator to execute a Python script with arguments in a subprocess.
"""
import subprocess
from airflow.models import BaseOperator
from typing import Any, Dict, List, Optional
import shlex

class PythonScriptOperator(BaseOperator):
    """
    Executes a Python script as a subprocess, passing arguments as CLI parameters.

    :param script_path: Path to the Python script to execute
    :param script_args: List of arguments to pass to the script (optional)
    :param python_bin: Python executable to use (default: 'python3')
    """
    template_fields = ('script_path', 'script_args')
    ui_color = '#e6e6fa'

    def __init__(
        self,
        *,
        script_path: str,
        script_args: Optional[List[str]] = None,
        python_bin: str = 'python3',
        **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self.script_path = script_path
        self.script_args = script_args or []
        self.python_bin = python_bin

    def execute(self, context: Dict[str, Any]) -> int:
        cmd = [self.python_bin, self.script_path] + self.script_args
        self.log.info(f"Executing script: {' '.join(shlex.quote(str(c)) for c in cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.log.info(f"stdout:\n{result.stdout}")
        if result.stderr:
            self.log.warning(f"stderr:\n{result.stderr}")
        if result.returncode != 0:
            raise RuntimeError(f"Script failed with exit code {result.returncode}")
        return result.returncode
