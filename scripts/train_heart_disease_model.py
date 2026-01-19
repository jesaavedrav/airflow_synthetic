import sys
import pickle
import re
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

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


def _detect_target_column(df: pd.DataFrame) -> str:
    preferred_names = ['LABEL_HEART_DISEASE', 'HEART_DISEASE']
    for candidate in preferred_names:
        if candidate in df.columns:
            return candidate
    for col in df.columns:
        if 'HEART' in col and 'DISEASE' in col:
            return col
    raise ValueError("No se encontró una columna objetivo relacionada a HEART_DISEASE en el dataset.")


if len(sys.argv) != 3:
    print("Uso: python train_heart_disease_model.py <input_csv> <output_pkl>")
    sys.exit(1)

input_csv, output_pkl = sys.argv[1], sys.argv[2]

df = pd.read_csv(input_csv)
if df.empty:
    print(f"Error: el archivo {input_csv} está vacío.")
    sys.exit(2)

df = normalize_dataframe_columns(df)
target_col = _detect_target_column(df)
df = df.dropna(subset=[target_col])
drop_cols = {target_col} | METADATA_COLUMNS
X = df.drop(columns=list(drop_cols), errors='ignore')
y = normalize_target(df[target_col])

categorical_cols = X.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
numeric_cols = X.select_dtypes(include=['number']).columns.tolist()

transformers = []
if numeric_cols:
    transformers.append(
        (
            'num',
            Pipeline(steps=[('imputer', SimpleImputer(strategy='median'))]),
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
                    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse=False)),
                ]
            ),
            categorical_cols,
        )
    )

if not transformers:
    print("No se encontraron columnas numéricas ni categóricas para el entrenamiento.")
    sys.exit(3)

preprocessor = ColumnTransformer(transformers=transformers, remainder='drop')
model = Pipeline(
    steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=200, random_state=42)),
    ]
)

model.fit(X, y)

artifact = {
    'model_pipeline': model,
    'target_column': target_col,
    'feature_columns': X.columns.tolist(),
}

with open(output_pkl, 'wb') as f:
    pickle.dump(artifact, f)

print(f"Modelo entrenado y guardado en {output_pkl}")
