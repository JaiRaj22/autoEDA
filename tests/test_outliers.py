import unittest
import pandas as pd
import numpy as np
from src.eda_package.outliers import (
    remove_outliers_by_range,
    transform_log,
    transform_sqrt,
    transform_square,
    transform_cbrt,
    identify_outliers_iqr,
)

class TestOutliers(unittest.TestCase):

    def setUp(self):
        """Set up a sample DataFrame for testing."""
        self.df = pd.DataFrame({
            'a': np.arange(1, 101),
        })
        self.df_outliers = pd.DataFrame({
            'a': [1, 2, 3, 4, 5, 100],
        })

    def test_remove_outliers_by_range(self):
        df = remove_outliers_by_range(self.df.copy(), 'a', lower_quantile=0.05, upper_quantile=0.95)
        self.assertEqual(len(df), 90)
        self.assertEqual(df['a'].min(), 6)
        self.assertEqual(df['a'].max(), 95)

    def test_transform_log(self):
        df = transform_log(self.df.copy(), 'a')
        self.assertAlmostEqual(df['a'].iloc[0], np.log1p(1))

    def test_transform_sqrt(self):
        df = transform_sqrt(self.df.copy(), 'a')
        self.assertAlmostEqual(df['a'].iloc[0], np.sqrt(1))

    def test_transform_square(self):
        df = transform_square(self.df.copy(), 'a')
        self.assertAlmostEqual(df['a'].iloc[0], np.square(1))

    def test_transform_cbrt(self):
        df = transform_cbrt(self.df.copy(), 'a')
        self.assertAlmostEqual(df['a'].iloc[0], np.cbrt(1))

    def test_identify_outliers_iqr(self):
        outliers = identify_outliers_iqr(self.df_outliers.copy(), 'a')
        self.assertEqual(len(outliers), 1)
        self.assertEqual(outliers.iloc[0]['a'], 100)

if __name__ == '__main__':
    unittest.main()
