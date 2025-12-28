import pandas as pd
import re

df = pd.read_csv('your_csv_file_path')

def remove_ml(x):
    if isinstance(x, str):
        return re.sub(r'\s*ml\s*', '', x, flags=re.IGNORECASE)
    return x

df = df.applymap(remove_ml)

for col in df.columns:
    try:
        df[col] = pd.to_numeric(df[col])
    except:
        continue

num_cols = df.select_dtypes(include=['number']).columns
for col in num_cols:
    median = df[col].median()
    df[col].fillna(median, inplace=True)

df.to_csv('your_output_csv_path', index=False)
