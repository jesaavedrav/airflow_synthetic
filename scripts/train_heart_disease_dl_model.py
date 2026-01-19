import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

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


def detect_target_column(df: pd.DataFrame) -> str:
    preferred_names = ['LABEL_HEART_DISEASE', 'HEART_DISEASE']
    for candidate in preferred_names:
        if candidate in df.columns:
            return candidate
    for col in df.columns:
        if 'HEART' in col and 'DISEASE' in col:
            return col
    raise ValueError(
        f"Error: el archivo no contiene la columna objetivo de HEART_DISEASE. Columnas encontradas: {list(df.columns)}"
    )


if len(sys.argv) != 4:
    print(
        "Uso: python train_heart_disease_dl_model.py "
        "<input_csv> <output_model_h5> <output_preprocessor_pkl>"
    )
    sys.exit(1)

input_csv, output_model, preprocessor_path = sys.argv[1:4]

df = pd.read_csv(input_csv)
if df.empty:
    print(f"Error: el archivo {input_csv} está vacío.")
    sys.exit(2)

df = normalize_dataframe_columns(df)
target_col = detect_target_column(df)
df = df.dropna(subset=[target_col])
drop_cols = {target_col} | METADATA_COLUMNS
X = df.drop(columns=list(drop_cols), errors='ignore')
y = normalize_target(df[target_col])

categorical_cols = X.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()

transformers = []
if numeric_cols:
    transformers.append(
        (
            'num',
            Pipeline(
                steps=[
                    ('imputer', SimpleImputer(strategy='median')),
                    ('scaler', StandardScaler()),
                ]
            ),
            numeric_cols,
        )
    )
if categorical_cols:
    transformers.append(
        (
            'cat',
            Pipeline(
                steps=[
                    ('imputer', SimpleImputer(strategy='most_frequent')),
                    ('encoder', OneHotEncoder(handle_unknown='ignore')),
                ]
            ),
            categorical_cols,
        )
    )

if not transformers:
    print("No se encontraron columnas para entrenar el modelo.")
    sys.exit(3)

preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')
X_processed = preprocessor.fit_transform(X)
if hasattr(X_processed, 'toarray'):
    X_processed = X_processed.toarray()
X_processed = np.asarray(X_processed, dtype=np.float32)

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
if len(label_encoder.classes_) != 2:
    print(
        f"Se esperaban exactamente 2 clases para HEART_DISEASE y se encontraron {label_encoder.classes_}. "
        "Actualmente el script solo soporta clasificación binaria."
    )
    sys.exit(4)

test_size = 0.2
random_state = 42
X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y_encoded, test_size=test_size, random_state=random_state
)


def build_model(input_dim: int) -> keras.Model:
    model = keras.Sequential(
        [
            layers.Dense(64, activation='relu', input_shape=(input_dim,)),
            layers.Dropout(0.2),
            layers.Dense(32, activation='relu'),
            layers.Dense(1, activation='sigmoid'),
        ]
    )
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


model = build_model(X_train.shape[1])
model.fit(X_train, y_train, epochs=50, batch_size=50, validation_split=0.2, verbose=2)

loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test accuracy: {acc:.4f}")

model.save(output_model)
print(f"Modelo guardado en {output_model}")

preprocessor_artifacts = {
    'preprocessor': preprocessor,
    'label_encoder': label_encoder,
    'target_column': target_col,
    'feature_columns': X.columns.tolist(),
}

preproc_path = Path(preprocessor_path)
preproc_path.parent.mkdir(parents=True, exist_ok=True)
with preproc_path.open('wb') as f:
    pickle.dump(preprocessor_artifacts, f)

print(f"Preprocesador guardado en {preprocessor_path}")
