import pandas as pd
import json
import sys
import numpy as np

if len(sys.argv) != 3:
    print("Usage: python compute_descriptive_stats.py <input_csv> <output_json>")
    sys.exit(1)

input_csv = sys.argv[1]
output_json = sys.argv[2]

df = pd.read_csv(input_csv)

def clean_nans(obj):
    if isinstance(obj, dict):
        return {k: clean_nans(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [clean_nans(x) for x in obj]
    elif isinstance(obj, float):
        if pd.isna(obj) or pd.isnull(obj) or obj == float('inf') or obj == float('-inf'):
            return None
        return obj
    return obj

def get_descriptive_stats(df):
    stats = {}
    for col in df.columns:
        col_data = df[col]
        col_stats = {
            'type': str(col_data.dtype),
            'count': int(col_data.count()),
            'unique': int(col_data.nunique(dropna=True)),
            'missing': int(col_data.isnull().sum()),
        }
        if pd.api.types.is_numeric_dtype(col_data):
            desc = col_data.describe(percentiles=[.25, .5, .75])
            col_stats.update({
                'mean': desc.get('mean', None),
                'std': desc.get('std', None),
                'min': desc.get('min', None),
                '25%': desc.get('25%', None),
                '50%': desc.get('50%', None),
                '75%': desc.get('75%', None),
                'max': desc.get('max', None),
                'skew': col_data.skew(),
                'kurtosis': col_data.kurtosis(),
            })
        elif pd.api.types.is_datetime64_any_dtype(col_data):
            col_stats.update({
                'min': str(col_data.min()),
                'max': str(col_data.max()),
            })
        else:
            top = col_data.mode().iloc[0] if not col_data.mode().empty else None
            freq = int((col_data == top).sum()) if top is not None else 0
            value_counts = col_data.value_counts(dropna=True).head(5).to_dict()
            col_stats.update({
                'top': top,
                'freq': freq,
                'value_counts': value_counts,
            })
        stats[col] = col_stats
    return stats

stats = get_descriptive_stats(df)
stats_clean = clean_nans(stats)
with open(output_json, 'w') as f:
    json.dump(stats_clean, f, indent=2, allow_nan=False, default=str)
