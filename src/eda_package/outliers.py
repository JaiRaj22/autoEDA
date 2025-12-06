import pandas as pd
import numpy as np

def remove_outliers_by_range(df, column, lower_quantile=0.05, upper_quantile=0.95):
    """
    Removes outliers from a specific column based on a given quantile range.

    Parameters:
    - df: pandas DataFrame
    - column: str, the name of the column to remove outliers from
    - lower_quantile: float, the lower quantile to use as the boundary
    - upper_quantile: float, the upper quantile to use as the boundary

    Returns:
    - pandas DataFrame
    """
    lower_bound = df[column].quantile(lower_quantile)
    upper_bound = df[column].quantile(upper_quantile)
    return df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]

def transform_log(df, column):
    """Applies a log transformation to a column."""
    df[column] = np.log1p(df[column])
    return df

def transform_sqrt(df, column):
    """Applies a square root transformation to a column."""
    df[column] = np.sqrt(df[column])
    return df

def transform_square(df, column):
    """Applies a square transformation to a column."""
    df[column] = np.square(df[column])
    return df

def transform_cbrt(df, column):
    """Applies a cube root transformation to a column."""
    df[column] = np.cbrt(df[column])
    return df

def identify_outliers_iqr(df, column):
    """
    Identifies outliers in a column using the IQR method.

    Parameters:
    - df: pandas DataFrame
    - column: str, the name of the column to identify outliers in

    Returns:
    - pandas DataFrame containing the outliers
    """
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return df[(df[column] < lower_bound) | (df[column] > upper_bound)]
