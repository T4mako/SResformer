import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

file_path = 'your_csv_file_path'
df = pd.read_csv(file_path)

volume_col = 'your_volume_column_name'
if df[volume_col].dtype == object:
    df[volume_col] = df[volume_col].str.replace('ml', '', regex=False).astype(float)

name_col = 'your_name_column'
label_col = 'your_label_column'
names = df[name_col]
y = df[label_col]
X = df.drop(columns=[name_col, label_col])

X = X.fillna(X.median(numeric_only=True))

X_pos = X[y == 1].reset_index(drop=True)
names_pos = names[y == 1].reset_index(drop=True)
original_len = len(X)

smote = SMOTE()
X_resampled, y_resampled = smote.fit_resample(X, y)

resampled_df = pd.DataFrame(X_resampled, columns=X.columns)
resampled_df.insert(0, label_col, y_resampled)

discrete_columns = [
    col for col in resampled_df.columns
    if resampled_df[col].dropna().nunique() <= 4 and
       set(resampled_df[col].dropna().unique()).issubset({0, 1, 2, 3})
]

resampled_names = list(names)
X_new = X_resampled[original_len:]
similarity_matrix = cosine_similarity(X_new, X_pos)

name_count = {}
for i, sim_row in enumerate(similarity_matrix):
    most_similar_idx = np.argmax(sim_row)
    base_name = names_pos.iloc[most_similar_idx]
    count = name_count.get(base_name, 1)
    new_name = f"{base_name}_{count}"
    resampled_names.append(new_name)
    name_count[base_name] = count + 1

resampled_df.insert(0, name_col, resampled_names)

for col in discrete_columns:
    resampled_df[col] = resampled_df[col].round().astype(int)

output_path = 'your_output_csv_path'
resampled_df.to_csv(output_path, index=False)
