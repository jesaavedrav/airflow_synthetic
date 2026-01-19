import json
import pickle
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support

METADATA_COLUMNS = {'INGESTED_AT', 'MESSAGE_ID', 'SOURCE', 'ENTITY_ID', 'FEATURE_TS'}
TARGET_POSITIVE_VALUES = {'1', 'yes', 'true', 'y', 'si', 'sí'}


def normalize_column_name(column: str) -> str:
    if not isinstance(column, str):
        column = str(column)
    column = column.strip()
    column = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', column)
    column = re.sub(r'[^0-9a-zA-Z]+', '_', column)
    column = re.sub(r'_+', '_', column)
    return column.strip('_').upper()


def normalize_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns={col: normalize_column_name(col) for col in df.columns})


def normalize_target(series: pd.Series) -> pd.Series:
    normalized = series.astype(str).str.strip().str.lower()
    return normalized.isin(TARGET_POSITIVE_VALUES).astype(int)


def usage() -> None:
    print("Uso: python evaluate_heart_disease_rf_model.py <modelo.pkl> <dataset_eval.csv> <salida_metrics.json>")
    sys.exit(1)


if len(sys.argv) != 4:
    usage()

model_path = Path(sys.argv[1])
evaluation_csv = Path(sys.argv[2])
metrics_output = Path(sys.argv[3])

if not model_path.exists():
    print(f"Error: no se encontró el modelo en {model_path}")
    sys.exit(2)
if not evaluation_csv.exists():
    print(f"Error: no se encontró el dataset de evaluación en {evaluation_csv}")
    sys.exit(3)

with model_path.open('rb') as f:
    artifact = pickle.load(f)

pipeline = artifact.get('model_pipeline')
target_col = artifact.get('target_column')

if pipeline is None or target_col is None:
    print("Error: el archivo de modelo no contiene la información necesaria (model_pipeline / target_column).")
    sys.exit(4)

df = pd.read_csv(evaluation_csv)
if df.empty:
    print(f"Error: el archivo {evaluation_csv} está vacío.")
    sys.exit(5)
df = normalize_dataframe_columns(df)
if target_col not in df.columns:
    print(f"Error: el dataset de evaluación no contiene la columna objetivo '{target_col}'.")
    sys.exit(6)

df = df.dropna(subset=[target_col])
drop_cols = {target_col} | METADATA_COLUMNS
X_eval = df.drop(columns=list(drop_cols), errors='ignore')
y_true = normalize_target(df[target_col])

y_pred = pipeline.predict(X_eval)

accuracy = accuracy_score(y_true, y_pred)
precision, recall, f1, _ = precision_recall_fscore_support(
    y_true, y_pred, average='weighted', zero_division=0
)
report = classification_report(y_true, y_pred, zero_division=0, output_dict=True)

metrics = {
    'accuracy': accuracy,
    'precision_weighted': precision,
    'recall_weighted': recall,
    'f1_weighted': f1,
    'classification_report': report,
    'target_column': target_col,
    'evaluation_rows': int(len(df)),
    'model_path': str(model_path),
    'evaluation_dataset': str(evaluation_csv),
}

metrics_output.parent.mkdir(parents=True, exist_ok=True)
metrics_output.write_text(json.dumps(metrics, indent=2), encoding='utf-8')

print(
    f"Evaluación completada. Accuracy: {accuracy:.4f} "
    f"- Precision (weighted): {precision:.4f} "
    f"- Recall (weighted): {recall:.4f} "
    f"- F1 (weighted): {f1:.4f}"
)

