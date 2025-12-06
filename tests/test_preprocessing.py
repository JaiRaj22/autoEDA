import unittest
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

class TestPreprocessing(unittest.TestCase):

    def setUp(self):
        """Set up a sample DataFrame for testing."""
        self.df = pd.DataFrame({
            'a': [1, 2, 3, 4, 5],
            'b': [1, 1, 1, 1, 1],
            'c': [1, 2, 3, 1, 2],
            'd': [1, 2, np.nan, 4, 5],
            'e': ['one', 'two', 'three', 'four', 'five']
        })
        self.df_dups = pd.DataFrame({
            'a': [1, 2, 3, 1],
            'b': ['A', 'B', 'C', 'A']
        })
        self.df_quasi = pd.DataFrame({
            'a': [1, 1, 1, 1, 1, 1, 1, 1, 1, 2],
            'b': ['A', 'A', 'A', 'A', 'A', 'A', 'A', 'A', 'A', 'B'],
            'c': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        })
        self.df_categorical = pd.DataFrame({
            'a': ['A', 'B', 'C', 'A', 'B'],
            'b': [1, 2, 3, 4, 5]
        })

    def test_handle_unique_values(self):
        df = handle_unique_values(self.df.copy(), threshold=0.9)
        self.assertNotIn('e', df.columns)

    def test_handle_duplicate_rows(self):
        df = handle_duplicate_rows(self.df_dups.copy())
        self.assertEqual(len(df), 3)

    def test_handle_same_values(self):
        df = handle_same_values(self.df.copy(), threshold=0.75)
        self.assertNotIn('b', df.columns)

    def test_handle_missing_values_impute_mean(self):
        df = handle_missing_values(self.df.copy(), strategy='impute', impute_method='mean')
        self.assertFalse(df['d'].isnull().any())
        self.assertAlmostEqual(df['d'].mean(), 3.0)

    def test_handle_missing_values_remove_rows(self):
        df = handle_missing_values(self.df.copy(), strategy='remove', axis=0)
        self.assertEqual(len(df), 4)

    def test_identify_quasi_constant(self):
        quasi_cols = identify_quasi_constant(self.df_quasi.copy(), threshold=0.9)
        self.assertEqual(quasi_cols, ['a', 'b'])

    def test_label_encode_categorical(self):
        df = label_encode_categorical(self.df_categorical.copy(), threshold=25)
        self.assertTrue(pd.api.types.is_numeric_dtype(df['a']))
        self.assertTrue(pd.api.types.is_numeric_dtype(df['b']))

if __name__ == '__main__':
    unittest.main()
