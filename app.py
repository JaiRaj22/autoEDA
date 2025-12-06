import streamlit as st
import pandas as pd
import numpy as np
from src.eda_package.preprocessing import (
    handle_unique_values,
    handle_duplicate_rows,
    handle_same_values,
    handle_missing_values,
    identify_quasi_constant,
    label_encode_categorical,
)
from src.eda_package.outliers import (
    identify_outliers_iqr,
    transform_log,
    transform_sqrt,
    transform_cbrt,
)
import matplotlib.pyplot as plt
import seaborn as sns
import io

st.title("Automated EDA Tool")

uploaded_file = st.file_uploader("Choose a CSV file", type="csv")

if uploaded_file is not None:
    with st.spinner("Loading data..."):
        df = pd.read_csv(uploaded_file)
        st.success("File successfully uploaded!")

    with st.spinner("Displaying initial data overview..."):
        st.header("Initial Data Overview")
        st.subheader("DataFrame Head")
        st.dataframe(df.head())

        st.subheader("DataFrame Shape")
        st.write(df.shape)

        st.subheader("DataFrame Info")
        buffer = io.StringIO()
        df.info(buf=buffer)
        s = buffer.getvalue()
        st.text(s)

    with st.spinner("Performing initial checks..."):
        st.header("Initial Checks")

        # Unique Values
        st.subheader("Unique Value Columns (Potential Identifiers)")
        unique_cols = [col for col in df.columns if df[col].nunique() == len(df)]
        if unique_cols:
            st.write("Columns with all unique values:", unique_cols)
            st.write(
                "These columns are often identifiers (like IDs) and may not be useful for modeling."
            )
        else:
            st.write("No columns with all unique values found.")

        # Quasi-Constant Columns
        st.subheader("Quasi-Constant Columns")
        quasi_constant_cols = identify_quasi_constant(df)
        if quasi_constant_cols:
            st.write(
                f"Quasi-constant columns found (threshold > 95% same value):",
                quasi_constant_cols,
            )
        else:
            st.write("No quasi-constant columns found.")

        # Duplicate Rows
        st.subheader("Duplicate Rows")
        num_duplicates = df.duplicated().sum()
        st.write(f"Number of duplicate rows found: {num_duplicates}")

        df_processed = df.copy()
        if num_duplicates > 0:
            df_processed = handle_duplicate_rows(df_processed)
            st.write("Duplicate rows have been removed for subsequent steps.")
            st.write("New DataFrame shape:", df_processed.shape)
        else:
            st.write("No duplicate rows to remove.")

    with st.spinner("Handling missing values..."):
        # --- Missing Value Handling ---
        st.header("Missing Value Handling")
        df_missing_handled = df_processed.copy()

        missing_info = df_missing_handled.isnull().sum()
        missing_percent = (missing_info / len(df_missing_handled)) * 100
        missing_data = pd.DataFrame(
            {"Missing Count": missing_info, "Missing Percentage": missing_percent}
        )
        missing_data = missing_data[missing_data["Missing Count"] > 0]

        if not missing_data.empty:
            st.write("Columns with missing values:")
            st.write(missing_data)

            # Handle columns with > 75% missing values
            cols_to_drop = missing_data[missing_data["Missing Percentage"] > 75].index
            if len(cols_to_drop) > 0:
                df_missing_handled = df_missing_handled.drop(columns=cols_to_drop)
                st.write(
                    f"Dropped columns with > 75% missing values: {list(cols_to_drop)}"
                )
            else:
                st.write("No columns with > 75% missing values to drop.")

            # Handle remaining missing values
            remaining_missing_cols = [
                col for col in missing_data.index if col not in cols_to_drop
            ]

            if remaining_missing_cols:
                st.subheader("Imputing remaining missing values...")
                for col in remaining_missing_cols:
                    if pd.api.types.is_numeric_dtype(df_missing_handled[col]):
                        skewness = df_missing_handled[col].skew()
                        st.write(f"Column '{col}' (Numeric) - Skewness: {skewness:.2f}")
                        if skewness > 1 or skewness < -1:
                            impute_value = df_missing_handled[col].mean()
                            impute_method = "mean"
                        else:
                            impute_value = df_missing_handled[col].median()
                            impute_method = "median"
                        df_missing_handled[col] = df_missing_handled[col].fillna(
                            impute_value
                        )
                        st.write(f" -> Imputed with {impute_method} ({impute_value:.2f})")
                    else:  # Categorical
                        impute_value = df_missing_handled[col].mode()[0]
                        impute_method = "mode"
                        df_missing_handled[col] = df_missing_handled[col].fillna(
                            impute_value
                        )
                        st.write(
                            f"Column '{col}' (Categorical) - Imputed with {impute_method} ({impute_value})"
                        )

                st.subheader("DataFrame after handling missing values:")
                st.write(df_missing_handled.head())
                st.write(
                    f"Missing values remaining: {df_missing_handled.isnull().sum().sum()}"
                )
            else:
                st.write("No remaining missing values to impute.")
        else:
            st.write("No missing values found in the dataset.")

    with st.spinner("Detecting and treating outliers..."):
        # --- Outlier Detection and Treatment ---
        st.header("Outlier Detection and Treatment")
        df_outliers_handled = df_missing_handled.copy()

        numeric_cols = df_outliers_handled.select_dtypes(include=np.number).columns
        if len(numeric_cols) > 0:
            st.write("Analyzing outliers for numeric columns...")
            for col in numeric_cols:
                st.subheader(f"Outlier Analysis for '{col}'")
                outliers = identify_outliers_iqr(df_outliers_handled, col)

                if not outliers.empty:
                    st.write(f"Found {len(outliers)} outliers in '{col}'.")
                    st.write(outliers)

                    # Boxplot
                    fig, ax = plt.subplots()
                    sns.boxplot(x=df_outliers_handled[col], ax=ax)
                    ax.set_title(f"Boxplot of '{col}'")
                    st.pyplot(fig)

                    # Skewness and Transformation
                    skewness = df_outliers_handled[col].skew()
                    st.write(f"Skewness of '{col}': {skewness:.2f}")

                    if skewness > 5:
                        if (df_outliers_handled[col] > 0).all():
                            df_outliers_handled[col] = np.log1p(
                                df_outliers_handled[col]
                            )
                            st.write(
                                f" -> Applied log transformation to '{col}' due to high skewness."
                            )
                        else:
                            st.write(
                                f" -> Log transformation skipped for '{col}' because it contains non-positive values."
                            )
                    elif skewness > 2:
                        df_outliers_handled[col] = np.cbrt(df_outliers_handled[col])
                        st.write(f" -> Applied cube root transformation to '{col}'.")
                    elif skewness > 1:
                        df_outliers_handled[col] = np.sqrt(df_outliers_handled[col])
                        st.write(f" -> Applied square root transformation to '{col}'.")

                else:
                    st.write(f"No outliers detected in '{col}'.")

            st.subheader("DataFrame after handling outliers:")
            st.write(df_outliers_handled.head())
        else:
            st.write("No numeric columns to analyze for outliers.")

    with st.spinner("Performing label encoding..."):
        # --- Label Encoding ---
        st.header("Label Encoding for Categorical Columns")
        df_encoded = df_outliers_handled.copy()

        categorical_cols = df_encoded.select_dtypes(
            include=["object", "category"]
        ).columns
        if len(categorical_cols) > 0:
            st.write(
                "Performing label encoding on categorical columns with < 25 unique values..."
            )
            df_encoded = label_encode_categorical(df_encoded, threshold=25)

            st.subheader("Final Processed DataFrame")
            st.write(df_encoded.head())

            st.subheader("Data Types of Final DataFrame")
            buffer = io.StringIO()
            df_encoded.info(buf=buffer)
            s = buffer.getvalue()
            st.text(s)
        else:
            st.write("No categorical columns to encode.")
            st.subheader("Final Processed DataFrame")
            st.write(df_encoded.head())

        # --- Download Processed Data ---
        st.header("Download Processed Data")

        @st.cache_data
        def convert_df(df):
            # IMPORTANT: Cache the conversion to prevent computation on every rerun
            return df.to_csv(index=False).encode("utf-8")

        csv = convert_df(df_encoded)

        st.download_button(
            label="Download data as CSV",
            data=csv,
            file_name="processed_data.csv",
            mime="text/csv",
        )


else:
    st.info("Please upload a CSV file to begin.")
