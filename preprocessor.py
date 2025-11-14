import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib

class DataPreprocessor:
    def __init__(self, categorical_cols, numerical_cols, label_col, benign_label):
        self.categorical_cols = categorical_cols
        self.numerical_cols = numerical_cols
        self.label_col = label_col
        self.benign_label = benign_label
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.categories = []
        self.numerical_medians = {}
        self._common_ports = {80, 443, 22, 53, 25, 21, 110, 143, 445, 3389, 8080}

    def _map_port(self, x):
        try:
            v = int(float(x))
        except Exception:
            return "unk"
        if v in self._common_ports:
            return f"p{v}"
        if v <= 1023:
            return "well"
        if v <= 49151:
            return "reg"
        if v <= 65535:
            return "dyn"
        return "unk"

    def fit(self, df: pd.DataFrame):
        for col in self.categorical_cols:
            le = LabelEncoder()
            s = df[col].dropna()
            if col == 'Destination Port':
                s = s.apply(self._map_port)
            else:
                s = s.astype(str)
            le.fit(s)
            self.label_encoders[col] = le
            self.categories.append(len(le.classes_) + 1)

        numerical_data = df[self.numerical_cols].copy()
        numerical_data.replace([np.inf, -np.inf], np.nan, inplace=True)
        for col in self.numerical_cols:
            median_val = numerical_data[col].median()
            self.numerical_medians[col] = median_val
            numerical_data[col] = numerical_data[col].fillna(median_val)
        self.scaler.fit(numerical_data)

    def transform(self, df: pd.DataFrame):
        df_copy = df.copy()
        y = (df_copy[self.label_col] != self.benign_label).astype(int)

        x_categorical_list = []
        for col, le in self.label_encoders.items():
            classes = list(le.classes_)
            mapping = {c: i for i, c in enumerate(classes)}
            unk_idx = len(classes)
            s = df_copy[col]
            if col == 'Destination Port':
                s = s.apply(self._map_port)
            else:
                s = s.astype(str)
            mapped = s.map(mapping)
            mapped = mapped.fillna(unk_idx).astype(int)
            x_categorical_list.append(mapped.values)
        x_categorical = np.vstack(x_categorical_list).T if x_categorical_list else np.empty((len(df_copy), 0), dtype=int)

        x_numerical_df = df_copy[self.numerical_cols].copy()
        x_numerical_df.replace([np.inf, -np.inf], np.nan, inplace=True)
        for col in self.numerical_cols:
            fill_val = self.numerical_medians.get(col, 0)
            x_numerical_df[col] = x_numerical_df[col].fillna(fill_val)
        x_numerical = self.scaler.transform(x_numerical_df)

        return x_categorical, x_numerical, y.values

    def save(self, filepath):
        joblib.dump(self, filepath)

    @staticmethod
    def load(filepath):
        return joblib.load(filepath)
