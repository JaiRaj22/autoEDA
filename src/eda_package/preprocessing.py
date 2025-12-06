import pandas as pd
import numpy as np

def handle_unique_values(df, threshold=0.9):
    """
    Identifies and removes columns with a high percentage of unique values.

    Parameters:
    - df: pandas DataFrame
    - threshold: float, percentage of unique values above which a column is removed

    Returns:
    - pandas DataFrame
    """
    unique_counts = df.nunique()
    unique_percent = unique_counts / len(df)
    cols_to_drop = unique_percent[unique_percent > threshold].index
    return df.drop(columns=cols_to_drop)

def handle_duplicate_rows(df):
    """
    Identifies and removes duplicate rows.

    Parameters:
    - df: pandas DataFrame

    Returns:
    - pandas DataFrame
    """
    return df.drop_duplicates()

def handle_same_values(df, threshold=0.75):
    """
    Identifies and removes columns with a high percentage of the same value.

    Parameters:
    - df: pandas DataFrame
    - threshold: float, percentage of the same value above which a column is removed

    Returns:
    - pandas DataFrame
    """
    cols_to_drop = []
    for col in df.columns:
        most_common_pct = df[col].value_counts(normalize=True).iloc[0]
        if most_common_pct > threshold:
            cols_to_drop.append(col)
    return df.drop(columns=cols_to_drop)

def handle_missing_values(df, strategy='impute', impute_method='mean', axis=0):
    """
    Handles missing values in a DataFrame.

    Parameters:
    - df: pandas DataFrame
    - strategy: str, 'impute' or 'remove'
    - impute_method: str, 'mean', 'median', or 'mode' (only for impute strategy)
    - axis: int, 0 to drop rows, 1 to drop columns (only for remove strategy)

    Returns:
    - pandas DataFrame
    """
    if strategy == 'impute':
        for col in df.columns:
            if df[col].isnull().any():
                if impute_method == 'mean':
                    fill_value = df[col].mean()
                elif impute_method == 'median':
                    fill_value = df[col].median()
                elif impute_method == 'mode':
                    fill_value = df[col].mode()[0]
                df[col] = df[col].fillna(fill_value)
    elif strategy == 'remove':
        df = df.dropna(axis=axis)
    return df

def identify_quasi_constant(df, threshold=0.95):
    """
    Identifies quasi-constant columns in a DataFrame.

    Parameters:
    - df: pandas DataFrame
    - threshold: float, the threshold for a column to be considered quasi-constant

    Returns:
    - list of column names that are quasi-constant
    """
    quasi_constant_cols = []
    for col in df.columns:
        most_common_pct = df[col].value_counts(normalize=True).iloc[0]
        if most_common_pct >= threshold:
            quasi_constant_cols.append(col)
    return quasi_constant_cols

def label_encode_categorical(df, threshold=25):
    """
    Performs label encoding on categorical columns with unique values less than the threshold.

    Parameters:
    - df: pandas DataFrame
    - threshold: int, the maximum number of unique values for a column to be label encoded

    Returns:
    - pandas DataFrame
    """
    df_encoded = df.copy()
    for col in df_encoded.select_dtypes(include=['object', 'category']).columns:
        if df_encoded[col].nunique() < threshold:
            df_encoded[col] = df_encoded[col].astype('category').cat.codes
    return df_encoded
