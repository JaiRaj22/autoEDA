# EDA Package

This Python package provides a set of functions to perform common Exploratory Data Analysis (EDA) steps before creating a machine learning model.

## Installation

To install the package, clone the repository and run the following command in the root directory:

```bash
pip install .
```

## Streamlit Application

To launch the interactive EDA tool, run the following command in your terminal:

```bash
streamlit run app.py
```

## Usage

### Pre-processing

```python
import pandas as pd
from src.eda_package.preprocessing import handle_unique_values, handle_duplicate_rows, handle_same_values, handle_missing_values

# Create a sample DataFrame
df = pd.DataFrame({
    'a': [1, 2, 3, 4, 5],
    'b': [1, 1, 1, 1, 1],
    'c': [1, 2, 3, 1, 2],
    'd': [1, 2, np.nan, 4, 5],
    'e': ['one', 'two', 'three', 'four', 'five']
})

# Handle unique values
df = handle_unique_values(df, threshold=0.9)

# Handle duplicate rows
df = handle_duplicate_rows(df)

# Handle columns with the same values
df = handle_same_values(df, threshold=0.75)

# Handle missing values
df = handle_missing_values(df, strategy='impute', impute_method='mean')
```

### Outlier Detection and Treatment

```python
import pandas as pd
import numpy as np
from src.eda_package.outliers import remove_outliers_by_range, transform_log

# Create a sample DataFrame
df = pd.DataFrame({
    'a': np.arange(1, 101),
})

# Remove outliers by range
df = remove_outliers_by_range(df, 'a', lower_quantile=0.05, upper_quantile=0.95)

# Apply a log transformation
df = transform_log(df, 'a')
```
