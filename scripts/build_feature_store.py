import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

FEATURE_STORE_VERSION = "v1"
TRUE_VALUES = {"yes", "y", "true", "1", "si", "sí"}
FALSE_VALUES = {"no", "n", "false", "0"}
SMOKER_CURRENT_VALUES = {"current", "smoker", "every day", "daily", "yes", "current smoker"}
SMOKER_FORMER_VALUES = {"former", "quit", "occasionally", "ex-smoker", "previous"}

FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "entity_id": "Identificador único entregado por MESSAGE_ID para rastrear al paciente.",
    "feature_ts": "Fecha/hora de referencia de la fila de features (derivada de INGESTED_AT).",
    "bmi": "Índice de masa corporal original normalizado.",
    "bmi_zscore": "Z-score del BMI dentro del lote procesado.",
    "weight_kg": "Peso en kilogramos.",
    "height_cm": "Altura en centímetros.",
    "weight_to_height_ratio": "Relación peso/altura para detectar outliers antropométricos.",
    "alcohol_units_per_week": "Consumo de alcohol reportado.",
    "fruit_score": "Porciones promedio de fruta.",
    "vegetable_score": "Porciones promedio de verduras verdes.",
    "fried_food_score": "Frecuencia de consumo de frituras/papas.",
    "fruit_veg_score": "Combinación aditiva de fruta + verdura.",
    "lifestyle_score": "Score agregado de hábitos (más alto es mejor).",
    "exercise_score": "Score ordinal derivado de la columna EXERCISE.",
    "general_health_score": "Score ordinal derivado de GENERAL_HEALTH.",
    "checkup_recency_score": "Score ordinal según la recencia de chequeos médicos.",
    "sex_female": "Indicador binario para sexo femenino.",
    "sex_male": "Indicador binario para sexo masculino.",
    "age_midpoint": "Edad estimada (punto medio) según AGE_CATEGORY.",
    "is_senior": "Indicador para pacientes de 60+ años.",
    "is_active_lifestyle": "Indicador calculado a partir de exercise/alimentación/smoking.",
    "smoker_risk_score": "Score de riesgo por hábito de fumar.",
    "chronic_condition_count": "Cantidad de condiciones crónicas reportadas.",
    "label_heart_disease": "Etiqueta objetivo HEART_DISEASE (si está disponible).",
}


def usage() -> None:
    print(
        "Uso: python build_feature_store.py "
        "<input_csv> <output_features_csv> <output_metadata_json>"
    )
    sys.exit(1)


def normalize_text(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower()


def normalize_column_name(column: str) -> str:
    if not isinstance(column, str):
        column = str(column)
    column = column.strip()
    column = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', column)
    column = re.sub(r'[^0-9a-zA-Z]+', '_', column)
    column = re.sub(r'_+', '_', column)
    return column.strip('_').upper()


def normalize_dataframe_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {col: normalize_column_name(col) for col in df.columns}
    return df.rename(columns=rename_map)


def get_series(df: pd.DataFrame, column: str) -> pd.Series:
    column = normalize_column_name(column)
    if column in df.columns:
        return df[column]
    return pd.Series([np.nan] * len(df), index=df.index)


def safe_numeric(series: pd.Series, index: pd.Index) -> pd.Series:
    if series is None:
        return pd.Series(np.nan, index=index)
    return pd.to_numeric(series, errors="coerce")


def zscore(series: pd.Series) -> pd.Series:
    mean = series.mean(skipna=True)
    std = series.std(skipna=True)
    if pd.isna(std) or std == 0:
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - mean) / std


def age_midpoint(value: str) -> float:
    if pd.isna(value):
        return np.nan
    value = str(value)
    numbers = re.findall(r"\d+", value)
    if len(numbers) >= 2:
        nums = list(map(int, numbers[:2]))
        return float(sum(nums) / len(nums))
    if numbers:
        return float(numbers[0])
    if "older" in value.lower():
        return 80.0
    return np.nan


def map_health_score(series: pd.Series) -> pd.Series:
    mapping = {
        "excellent": 5,
        "very good": 4,
        "good": 3,
        "fair": 2,
        "poor": 1,
    }
    normalized = normalize_text(series)
    return normalized.map(mapping)


def map_checkup_score(series: pd.Series) -> pd.Series:
    mapping = {
        "within past year": 4,
        "1 year ago": 3,
        "2 years ago": 2,
        "5 or more years ago": 1,
        "never": 0,
    }
    normalized = normalize_text(series)
    result = normalized.map(mapping)
    result = result.fillna(normalized.str.contains("year").astype(int) * 2)
    return result


def map_exercise_score(series: pd.Series) -> pd.Series:
    normalized = normalize_text(series)
    mapping = {
        "daily": 5,
        "every day": 5,
        "everyday": 5,
        "5+ times/week": 4,
        "3-4 times/week": 4,
        "3 times/week": 4,
        "weekly": 3,
        "once a week": 3,
        "1-2 times/week": 3,
        "occasionally": 2,
        "rarely": 2,
        "monthly": 2,
        "never": 1,
        "no": 1,
    }
    score = normalized.map(mapping)
    bool_score = normalized.isin(TRUE_VALUES).astype(int) * 3
    score = score.fillna(bool_score)
    return score


def map_smoker_risk(series: pd.Series) -> pd.Series:
    normalized = normalize_text(series)
    risk = pd.Series(0, index=series.index, dtype=float)
    risk[normalized.isin(SMOKER_FORMER_VALUES)] = 1.0
    risk[normalized.isin(SMOKER_CURRENT_VALUES)] = 2.0
    risk[~normalized.isin(SMOKER_FORMER_VALUES | SMOKER_CURRENT_VALUES)] = 0.0
    return risk


def is_active_lifestyle(exercise_score: pd.Series, smoker_risk: pd.Series, lifestyle: pd.Series) -> pd.Series:
    composite = (
        exercise_score.fillna(0) * 0.4
        + lifestyle.fillna(0) * 0.4
        - smoker_risk.fillna(0) * 0.2
    )
    return (composite >= composite.median(skipna=True)).astype(int)


def chronic_condition_count(df: pd.DataFrame) -> pd.Series:
    condition_cols = [
        "SKIN_CANCER",
        "OTHER_CANCER",
        "DEPRESSION",
        "DIABETES",
        "ARTHRITIS",
    ]
    count = pd.Series(0, index=df.index, dtype=float)
    for col in condition_cols:
        if col in df.columns:
            normalized = normalize_text(df[col])
            count += normalized.isin(TRUE_VALUES).astype(int)
    return count


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    if "MESSAGE_ID" not in df.columns:
        df["MESSAGE_ID"] = df.index.astype(str)
    features = pd.DataFrame(index=df.index)
    features["entity_id"] = df["MESSAGE_ID"].astype(str)

    ingested = pd.to_datetime(get_series(df, "INGESTED_AT"), errors="coerce")
    ingested = ingested.fillna(datetime.utcnow())
    features["feature_ts"] = ingested.dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    features["bmi"] = safe_numeric(df.get("BMI"), df.index)
    features["bmi_zscore"] = zscore(features["bmi"])
    features["weight_kg"] = safe_numeric(df.get("WEIGHT_KG"), df.index)
    features["height_cm"] = safe_numeric(df.get("HEIGHT_CM"), df.index)
    features["weight_to_height_ratio"] = features["weight_kg"] / features["height_cm"]

    features["alcohol_units_per_week"] = safe_numeric(df.get("ALCOHOL_CONSUMPTION"), df.index)
    features["fruit_score"] = safe_numeric(df.get("FRUIT_CONSUMPTION"), df.index)
    features["vegetable_score"] = safe_numeric(df.get("GREEN_VEGETABLES_CONSUMPTION"), df.index)
    features["fried_food_score"] = safe_numeric(df.get("FRIED_POTATO_CONSUMPTION"), df.index)
    features["fruit_veg_score"] = features["fruit_score"] + features["vegetable_score"]

    exercise_score = map_exercise_score(get_series(df, "EXERCISE"))
    features["exercise_score"] = exercise_score

    general_health_score = map_health_score(get_series(df, "GENERAL_HEALTH"))
    features["general_health_score"] = general_health_score

    checkup_score = map_checkup_score(get_series(df, "CHECKUP"))
    features["checkup_recency_score"] = checkup_score

    normalized_sex = normalize_text(get_series(df, "SEX"))
    features["sex_female"] = (normalized_sex == "female").astype(int)
    features["sex_male"] = (normalized_sex == "male").astype(int)

    age_series = get_series(df, "AGE_CATEGORY").apply(age_midpoint)
    features["age_midpoint"] = age_series
    features["is_senior"] = (age_series >= 60).astype(int)

    smoker_risk = map_smoker_risk(get_series(df, "SMOKING_HISTORY"))
    features["smoker_risk_score"] = smoker_risk

    lifestyle_components = (
        exercise_score.fillna(0) * 0.4
        + zscore(features["fruit_veg_score"]).fillna(0) * 0.3
        - zscore(features["fried_food_score"]).fillna(0) * 0.2
        - zscore(features["alcohol_units_per_week"]).fillna(0) * 0.1
    )
    features["lifestyle_score"] = lifestyle_components
    features["is_active_lifestyle"] = is_active_lifestyle(
        exercise_score, smoker_risk, lifestyle_components
    )

    features["chronic_condition_count"] = chronic_condition_count(df)

    if "HEART_DISEASE" in df.columns:
        normalized_target = normalize_text(df["HEART_DISEASE"])
        features["label_heart_disease"] = normalized_target.isin(TRUE_VALUES).astype(int)

    return features


def build_metadata(features: pd.DataFrame, source_path: str) -> Dict[str, object]:
    metadata_features: List[Dict[str, object]] = []
    for column in features.columns:
        col_data = features[column]
        entry = {
            "name": column,
            "dtype": str(col_data.dtype),
            "description": FEATURE_DESCRIPTIONS.get(column, ""),
        }
        if pd.api.types.is_numeric_dtype(col_data):
            entry["stats"] = {
                "mean": float(col_data.mean(skipna=True)) if not col_data.empty else None,
                "std": float(col_data.std(skipna=True)) if not col_data.empty else None,
                "min": float(col_data.min(skipna=True)) if not col_data.empty else None,
                "max": float(col_data.max(skipna=True)) if not col_data.empty else None,
            }
        else:
            entry["stats"] = {
                "unique": int(col_data.nunique(dropna=True)),
                "most_common": col_data.mode(dropna=True).iloc[0]
                if not col_data.mode(dropna=True).empty
                else None,
            }
        metadata_features.append(entry)

    return {
        "feature_store_version": FEATURE_STORE_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset": source_path,
        "row_count": int(len(features)),
        "entity_key": "entity_id",
        "features": metadata_features,
    }


def main() -> None:
    if len(sys.argv) != 4:
        usage()

    input_csv = Path(sys.argv[1])
    output_features_csv = Path(sys.argv[2])
    output_metadata_json = Path(sys.argv[3])

    if not input_csv.exists():
        print(f"Error: no existe el archivo de entrada {input_csv}")
        sys.exit(2)

    df = pd.read_csv(input_csv)
    if df.empty:
        print(f"Error: el archivo {input_csv} está vacío.")
        sys.exit(3)

    df = normalize_dataframe_columns(df)

    features = build_features(df)
    metadata = build_metadata(features, str(input_csv))

    output_features_csv.parent.mkdir(parents=True, exist_ok=True)
    output_metadata_json.parent.mkdir(parents=True, exist_ok=True)

    features.to_csv(output_features_csv, index=False)
    output_metadata_json.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(
        f"Feature store generado ({len(features)} filas). "
        f"Features: {output_features_csv} | Metadata: {output_metadata_json}"
    )


if __name__ == "__main__":
    main()

