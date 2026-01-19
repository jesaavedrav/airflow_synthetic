import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support
from tensorflow import keras

METADATA_COLUMNS = {'INGESTED_AT', 'MESSAGE_ID', 'SOURCE', 'ENTITY_ID', 'FEATURE_TS'}
TARGET_POSITIVE_VALUES = {'1', 'yes', 'true', 'y', 'si', 'sí'}


def usage() -> None:
    print(
        "Uso: python evaluate_heart_disease_dl_model.py "
        "<modelo.h5> <preprocesador.pkl> <dataset_eval.csv> <salida_metrics.json>"
    )
    sys.exit(1)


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


if len(sys.argv) != 5:
    usage()

model_path = Path(sys.argv[1])
preprocessor_path = Path(sys.argv[2])
evaluation_csv = Path(sys.argv[3])
metrics_output = Path(sys.argv[4])

for path, desc in [
    (model_path, "modelo"),
    (preprocessor_path, "preprocesador"),
    (evaluation_csv, "dataset de evaluación"),
]:
    if not path.exists():
        print(f"Error: no se encontró el {desc} en {path}")
        sys.exit(2)

with preprocessor_path.open('rb') as f:
    artifacts = pickle.load(f)

preprocessor = artifacts.get('preprocessor')
label_encoder = artifacts.get('label_encoder')
target_col = artifacts.get('target_column')

if preprocessor is None or label_encoder is None or target_col is None:
    print("Error: el archivo de preprocesador no contiene los objetos necesarios.")
    sys.exit(3)

df = pd.read_csv(evaluation_csv)
if df.empty:
    print(f"Error: el archivo {evaluation_csv} está vacío.")
    sys.exit(4)
df = normalize_dataframe_columns(df)
if target_col not in df.columns:
    print(f"Error: el dataset de evaluación no contiene la columna '{target_col}'.")
    sys.exit(5)

df = df.dropna(subset=[target_col])
drop_cols = {target_col} | METADATA_COLUMNS
X_eval = df.drop(columns=list(drop_cols), errors='ignore')
y_true = normalize_target(df[target_col])

X_processed = preprocessor.transform(X_eval)
if hasattr(X_processed, 'toarray'):
    X_processed = X_processed.toarray()
X_processed = np.asarray(X_processed, dtype=np.float32)

model = keras.models.load_model(model_path)
y_pred_prob = model.predict(X_processed, verbose=0).ravel()
y_pred_encoded = (y_pred_prob >= 0.5).astype(int)
y_pred_encoded = np.clip(y_pred_encoded, 0, len(label_encoder.classes_) - 1)
y_pred_labels = label_encoder.inverse_transform(y_pred_encoded)

accuracy = accuracy_score(y_true, y_pred_labels)
precision, recall, f1, _ = precision_recall_fscore_support(
    y_true, y_pred_labels, average='weighted', zero_division=0
)
report = classification_report(y_true, y_pred_labels, zero_division=0, output_dict=True)

metrics = {
    'accuracy': float(accuracy),
    'precision_weighted': float(precision),
    'recall_weighted': float(recall),
    'f1_weighted': float(f1),
    'classification_report': report,
    'target_column': target_col,
    'evaluation_rows': int(len(df)),
    'model_path': str(model_path),
    'preprocessor_path': str(preprocessor_path),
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

