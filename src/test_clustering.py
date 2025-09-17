# test_clustering.py
"""Test module for clustering system."""

import unittest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import shutil
import json
import logging
from unittest.mock import Mock, patch, MagicMock

from config import ClusteringConfig
from io_handler import IOHandler
from preprocessing import DataPreprocessor
from clustering_strategies import (
    KMeansStrategy,
    DBSCANStrategy,
    MeanShiftStrategy,
    ClusteringContext
)


class TestClusteringConfig(unittest.TestCase):
    """Test cases for ClusteringConfig."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = ClusteringConfig()
        self.assertEqual(config.k, 3)
        self.assertEqual(config.null_handling, "median")
        self.assertEqual(config.outlier_handling, "iqr")
        self.assertEqual(config.algorithm, "kmeans")
        self.assertEqual(len(config.features), 15)
        self.assertTrue("STD_RTD146" in config.features)
    
    def test_config_validation(self):
        """Test configuration validation."""
        # Valid config
        config = ClusteringConfig()
        config.validate()  # Should not raise
        
        # Invalid k
        config.k = 0
        with self.assertRaises(ValueError):
            config.validate()
        
        # Invalid features
        config.k = 3
        config.features = []
        with self.assertRaises(ValueError):
            config.validate()
        
        # Invalid years
        config.features = ["STD_RTD146"]
        config.years = []
        with self.assertRaises(ValueError):
            config.validate()
        
        # Invalid outlier percentile
        config.years = [2020]
        config.outlier_percentile = 60
        with self.assertRaises(ValueError):
            config.validate()
    
    def test_config_save_load(self):
        """Test saving and loading configuration."""
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            filepath = Path(f.name)
        
        try:
            # Create and save config
            config = ClusteringConfig(
                k=5,
                algorithm="dbscan",
                years=[2019, 2020],
                features=["STD_RTD146", "STD_RTD71"]
            )
            config.save(filepath)
            
            # Load config
            loaded_config = ClusteringConfig.load(filepath)
            
            self.assertEqual(loaded_config.k, 5)
            self.assertEqual(loaded_config.algorithm, "dbscan")
            self.assertEqual(loaded_config.years, [2019, 2020])
            self.assertEqual(len(loaded_config.features), 2)
        finally:
            filepath.unlink()


class TestIOHandler(unittest.TestCase):
    """Test cases for IOHandler."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.data_path = Path(self.temp_dir) / "data"
        self.output_path = Path(self.temp_dir) / "output"
        self.data_path.mkdir()
        
        self.io_handler = IOHandler(self.data_path, self.output_path)
        
        # Create sample data
        self.sample_data = pd.DataFrame({
            'taxcode': ['0106395799', '0106397644', '0106437061'],
            'sector_unique_id': ['62010', 'M70200', '47599'],
            'yearreport': [2017, 2018, 2019],
            'STD_RTD146': [0.0, 0.0, 0.0],
            'STD_RTD71': [0.0, 0.0, 0.0],
            'STD_RTD96': [53.22, 6.90, -21.99],
            'STD_RTD97': [np.nan, np.nan, np.nan],
            'STD_RTD98': [1.03, 1.0, 1.81]
        })
    
    def tearDown(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir)
    
    def test_read_csv_success(self):
        """Test successful CSV reading."""
        # Save sample data
        csv_path = self.data_path / "test_data.csv"
        self.sample_data.to_csv(csv_path, index=False)
        
        # Read data
        df = self.io_handler.read_csv("test_data.csv")
        
        self.assertEqual(len(df), 3)
        self.assertEqual(list(df.columns), list(self.sample_data.columns))
    
    def test_read_csv_file_not_found(self):
        """Test reading non-existent file."""
        with self.assertRaises(FileNotFoundError):
            self.io_handler.read_csv("non_existent.csv")
    
    def test_read_csv_empty_file(self):
        """Test reading empty file."""
        csv_path = self.data_path / "empty.csv"
        csv_path.touch()
        
        with self.assertRaises(pd.errors.EmptyDataError):
            self.io_handler.read_csv("empty.csv")
    
    def test_write_clustering_results(self):
        """Test writing clustering results."""
        # Prepare data with clustering results
        df = self.sample_data.copy()
        df['STD_RTD96_normalized'] = [0.0, 0.5, 1.0]
        df['cluster_label'] = [0, 1, 0]
        
        # Write results
        output_path = self.io_handler.write_clustering_results(
            df, "STD_RTD96", "kmeans"
        )
        
        # Check file exists
        self.assertTrue(output_path.exists())
        
        # Read and verify content
        result_df = pd.read_csv(output_path)
        self.assertIn('taxcode', result_df.columns)
        self.assertIn('cluster_label', result_df.columns)
        self.assertIn('STD_RTD96', result_df.columns)
        self.assertIn('STD_RTD96_normalized', result_df.columns)
    
    def test_list_csv_files(self):
        """Test listing CSV files."""
        # Create multiple CSV files
        (self.data_path / "file1.csv").touch()
        (self.data_path / "file2.csv").touch()
        (self.data_path / "file3.txt").touch()  # Non-CSV file
        
        csv_files = self.io_handler.list_csv_files()
        
        self.assertEqual(len(csv_files), 2)
        self.assertIn("file1.csv", csv_files)
        self.assertIn("file2.csv", csv_files)
        self.assertNotIn("file3.txt", csv_files)


class TestDataPreprocessor(unittest.TestCase):
    """Test cases for DataPreprocessor."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.preprocessor = DataPreprocessor(
            null_handling="median",
            outlier_handling="iqr",
            outlier_percentile=5.0
        )
        
        # Create sample data
        self.sample_data = pd.DataFrame({
            'taxcode': ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J'],
            'sector_unique_id': ['S1'] * 10,
            'yearreport': [2017, 2017, 2018, 2018, 2019, 2019, 2020, 2020, 2021, 2021],
            'STD_RTD96': [1, 2, 3, 4, 5, 100, 7, 8, np.nan, 10],  # Contains outlier and null
            'STD_RTD97': [np.nan] * 10,  # All nulls
            'STD_RTD98': list(range(10))  # Normal values
        })
    
    def test_filter_by_years(self):
        """Test filtering by years."""
        df_filtered = self.preprocessor.filter_by_years(
            self.sample_data, [2018, 2019]
        )
        
        self.assertEqual(len(df_filtered), 4)
        self.assertTrue(all(df_filtered['yearreport'].isin([2018, 2019])))
    
    def test_filter_by_years_missing_column(self):
        """Test filtering when year column is missing."""
        df = self.sample_data.drop('yearreport', axis=1)
        df_filtered = self.preprocessor.filter_by_years(df, [2018])
        
        # Should return original dataframe
        self.assertEqual(len(df_filtered), len(df))
    
    def test_analyze_null_values(self):
        """Test null value analysis."""
        null_stats = self.preprocessor.analyze_null_values(
            self.sample_data,
            ['STD_RTD96', 'STD_RTD97', 'STD_RTD98']
        )
        
        self.assertEqual(len(null_stats), 3)
        
        # Check STD_RTD96 (1 null out of 10)
        rtd96_stats = null_stats[null_stats['feature'] == 'STD_RTD96'].iloc[0]
        self.assertEqual(rtd96_stats['null_count'], 1)
        self.assertEqual(rtd96_stats['null_percentage'], 10.0)
        
        # Check STD_RTD97 (all nulls)
        rtd97_stats = null_stats[null_stats['feature'] == 'STD_RTD97'].iloc[0]
        self.assertEqual(rtd97_stats['null_count'], 10)
        self.assertEqual(rtd97_stats['null_percentage'], 100.0)
    
    def test_handle_null_values_none(self):
        """Test null handling with 'none' mode."""
        preprocessor = DataPreprocessor(null_handling="none")
        df = preprocessor.handle_null_values(self.sample_data, 'STD_RTD96')
        
        # Should keep nulls
        self.assertEqual(df['STD_RTD96'].isnull().sum(), 1)
    
    def test_handle_null_values_skip(self):
        """Test null handling with 'skip' mode."""
        preprocessor = DataPreprocessor(null_handling="skip")
        df = preprocessor.handle_null_values(self.sample_data, 'STD_RTD96')
        
        # Should remove rows with nulls
        self.assertEqual(len(df), 9)
        self.assertEqual(df['STD_RTD96'].isnull().sum(), 0)
    
    def test_handle_null_values_median(self):
        """Test null handling with 'median' mode."""
        df = self.preprocessor.handle_null_values(self.sample_data, 'STD_RTD96')
        
        # Should fill with median
        self.assertEqual(df['STD_RTD96'].isnull().sum(), 0)
        # Median of [1,2,3,4,5,100,7,8,10] = 5
        filled_value = df[df['taxcode'] == 'I']['STD_RTD96'].iloc[0]
        self.assertEqual(filled_value, 5.0)
    
    def test_handle_outliers_iqr(self):
        """Test outlier handling with IQR method."""
        df = self.sample_data.copy()
        df = self.preprocessor.handle_null_values(df, 'STD_RTD96')  # Fill nulls first
        df = self.preprocessor.handle_outliers(df, 'STD_RTD96')
        
        # Should remove the outlier (100)
        self.assertNotIn(100, df['STD_RTD96'].values)
        self.assertTrue(len(df) < 10)
    
    def test_handle_outliers_percentile(self):
        """Test outlier handling with percentile method."""
        preprocessor = DataPreprocessor(
            null_handling="median",
            outlier_handling="percentile",
            outlier_percentile=10.0
        )
        
        df = self.sample_data.copy()
        df = preprocessor.handle_null_values(df, 'STD_RTD96')
        df = preprocessor.handle_outliers(df, 'STD_RTD96')
        
        # Should remove extreme values
        self.assertTrue(len(df) < 10)
    
    def test_handle_outliers_none(self):
        """Test outlier handling with 'none' mode."""
        preprocessor = DataPreprocessor(outlier_handling="none")
        df = self.sample_data.copy()
        df = preprocessor.handle_outliers(df, 'STD_RTD96')
        
        # Should keep all values
        self.assertEqual(len(df), 10)
    
    def test_normalize_feature(self):
        """Test feature normalization."""
        df = self.sample_data.copy()
        df = self.preprocessor.handle_null_values(df, 'STD_RTD98')
        df = self.preprocessor.normalize_feature(df, 'STD_RTD98')
        
        # Check normalized column exists
        self.assertIn('STD_RTD98_normalized', df.columns)
        
        # Check range is [0, 1]
        normalized_values = df['STD_RTD98_normalized'].values
        self.assertAlmostEqual(normalized_values.min(), 0.0, places=4)
        self.assertAlmostEqual(normalized_values.max(), 1.0, places=4)
    
    def test_preprocess_feature_complete(self):
        """Test complete preprocessing pipeline."""
        df = self.preprocessor.preprocess_feature(
            self.sample_data,
            'STD_RTD96',
            years=[2018, 2019, 2020]
        )
        
        # Should have filtered years, handled nulls, removed outliers, and normalized
        self.assertTrue(all(df['yearreport'].isin([2018, 2019, 2020])))
        self.assertEqual(df['STD_RTD96'].isnull().sum(), 0)
        self.assertIn('STD_RTD96_normalized', df.columns)
        self.assertNotIn(100, df['STD_RTD96'].values)  # Outlier removed
    
    def test_preprocess_feature_missing(self):
        """Test preprocessing with missing feature."""
        with self.assertRaises(ValueError):
            self.preprocessor.preprocess_feature(
                self.sample_data,
                'NON_EXISTENT_FEATURE'
            )


class TestClusteringStrategies(unittest.TestCase):
    """Test cases for clustering strategies."""
    
    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        # Create sample 1D data with clear clusters
        self.data_1d = np.concatenate([
            np.random.normal(0, 0.1, 30),
            np.random.normal(3, 0.1, 30),
            np.random.normal(6, 0.1, 30)
        ])
        np.random.shuffle(self.data_1d)
    
    def test_kmeans_strategy(self):
        """Test K-Means clustering strategy."""
        strategy = KMeansStrategy(n_clusters=3)
        labels = strategy.fit_predict(self.data_1d)
        
        # Check correct number of clusters
        unique_labels = np.unique(labels)
        self.assertEqual(len(unique_labels), 3)
        
        # Check all points are labeled
        self.assertEqual(len(labels), len(self.data_1d))
        
        # Check cluster centers exist
        centers = strategy.get_cluster_centers()
        self.assertIsNotNone(centers)
        self.assertEqual(len(centers), 3)
        
        # Check params
        params = strategy.get_params()
        self.assertEqual(params['algorithm'], 'kmeans')
        self.assertEqual(params['n_clusters'], 3)
    
    def test_dbscan_strategy(self):
        """Test DBSCAN clustering strategy."""
        strategy = DBSCANStrategy(eps=0.5, min_samples=5)
        labels = strategy.fit_predict(self.data_1d)
        
        # Check labels exist
        self.assertEqual(len(labels), len(self.data_1d))
        
        # Check params
        params = strategy.get_params()
        self.assertEqual(params['algorithm'], 'dbscan')
        self.assertEqual(params['eps'], 0.5)
        self.assertEqual(params['min_samples'], 5)
        
        # Check number of clusters
        n_clusters = strategy.get_n_clusters()
        self.assertGreater(n_clusters, 0)
    
    def test_meanshift_strategy(self):
        """Test Mean Shift clustering strategy."""
        strategy = MeanShiftStrategy(bandwidth=1.0)
        labels = strategy.fit_predict(self.data_1d)
        
        # Check labels exist
        self.assertEqual(len(labels), len(self.data_1d))
        
        # Check params
        params = strategy.get_params()
        self.assertEqual(params['algorithm'], 'meanshift')
        self.assertEqual(params['bandwidth'], 1.0)
        
        # Check clusters exist
        unique_labels = np.unique(labels)
        self.assertGreater(len(unique_labels), 0)
    
    def test_meanshift_auto_bandwidth(self):
        """Test Mean Shift with automatic bandwidth."""
        strategy = MeanShiftStrategy(bandwidth=None)
        labels = strategy.fit_predict(self.data_1d)
        
        self.assertEqual(len(labels), len(self.data_1d))
        self.assertIsNone(strategy.get_params()['bandwidth'])


class TestClusteringContext(unittest.TestCase):
    """Test cases for ClusteringContext."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.sample_df = pd.DataFrame({
            'taxcode': ['A', 'B', 'C', 'D', 'E'],
            'sector_unique_id': ['S1'] * 5,
            'STD_RTD96': [1, 2, 10, 11, 20],
            'STD_RTD96_normalized': [0.0, 0.05, 0.47, 0.53, 1.0]
        })
    
    def test_context_initialization(self):
        """Test context initialization."""
        strategy = KMeansStrategy(n_clusters=2)
        context = ClusteringContext(strategy)
        
        self.assertIsInstance(context.strategy, KMeansStrategy)
    
    def test_context_set_strategy(self):
        """Test changing strategy."""
        context = ClusteringContext(KMeansStrategy(n_clusters=2))
        
        # Change to DBSCAN
        new_strategy = DBSCANStrategy()
        context.set_strategy(new_strategy)
        
        self.assertIsInstance(context.strategy, DBSCANStrategy)
    
    def test_context_cluster_with_normalized(self):
        """Test clustering with normalized feature."""
        strategy = KMeansStrategy(n_clusters=2)
        context = ClusteringContext(strategy)
        
        df_result = context.cluster(self.sample_df, 'STD_RTD96')
        
        # Check cluster labels added
        self.assertIn('cluster_label', df_result.columns)
        
        # Check all rows have labels
        self.assertEqual(df_result['cluster_label'].isnull().sum(), 0)
        
        # Check correct number of clusters
        unique_labels = df_result['cluster_label'].unique()
        self.assertEqual(len(unique_labels), 2)
    
    def test_context_cluster_without_normalized(self):
        """Test clustering without normalized feature."""
        df = self.sample_df.drop('STD_RTD96_normalized', axis=1)
        
        strategy = KMeansStrategy(n_clusters=2)
        context = ClusteringContext(strategy)
        
        df_result = context.cluster(df, 'STD_RTD96')
        
        # Should still work with original feature
        self.assertIn('cluster_label', df_result.columns)
        self.assertEqual(len(df_result), len(df))


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete pipeline."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.data_path = Path(self.temp_dir) / "data"
        self.output_path = Path(self.temp_dir) / "output"
        self.data_path.mkdir()
        
        # Create realistic sample data
        np.random.seed(42)
        n_samples = 100
        self.test_data = pd.DataFrame({
            'taxcode': [f'TAX{i:04d}' for i in range(n_samples)],
            'sector_unique_id': np.random.choice(['S1', 'S2', 'S3'], n_samples),
            'yearreport': np.random.choice([2018, 2019, 2020], n_samples),
            'STD_RTD146': np.random.normal(50, 20, n_samples),
            'STD_RTD71': np.random.normal(30, 10, n_samples),
            'STD_RTD96': np.concatenate([
                np.random.normal(10, 2, 40),
                np.random.normal(50, 5, 40),
                np.random.normal(100, 10, 20)
            ])
        })
        
        # Add some nulls
        null_indices = np.random.choice(n_samples, 10, replace=False)
        self.test_data.loc[null_indices, 'STD_RTD146'] = np.nan
        
        # Save test data
        self.test_data.to_csv(self.data_path / "test_data.csv", index=False)
    
    def tearDown(self):
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir)
    
    def test_complete_pipeline(self):
        """Test complete pipeline from data loading to results."""
        # Configuration
        config = ClusteringConfig(
            data_path=self.data_path,
            output_path=self.output_path,
            k=3,
            features=['STD_RTD146', 'STD_RTD71', 'STD_RTD96'],
            years=[2019, 2020],
            null_handling='median',
            outlier_handling='iqr',
            algorithm='kmeans'
        )
        
        # IO Handler
        io_handler = IOHandler(config.data_path, config.output_path)
        
        # Preprocessor
        preprocessor = DataPreprocessor(
            null_handling=config.null_handling,
            outlier_handling=config.outlier_handling
        )
        
        # Clustering
        strategy = KMeansStrategy(n_clusters=config.k)
        context = ClusteringContext(strategy)
        
        # Load data
        df = io_handler.read_csv("test_data.csv")
        
        # Process each feature
        for feature in config.features:
            if feature in df.columns:
                # Preprocess
                df_processed = preprocessor.preprocess_feature(
                    df, feature, config.years
                )
                
                # Cluster
                df_clustered = context.cluster(df_processed, feature)
                
                # Save results
                output_file = io_handler.write_clustering_results(
                    df_clustered, feature, config.algorithm
                )
                
                # Verify output exists
                self.assertTrue(output_file.exists())
                
                # Verify content
                result_df = pd.read_csv(output_file)
                self.assertIn('cluster_label', result_df.columns)
                self.assertIn('taxcode', result_df.columns)
    
    def test_pipeline_with_different_algorithms(self):
        """Test pipeline with different clustering algorithms."""
        algorithms = [
            ('kmeans', KMeansStrategy(n_clusters=3)),
            ('dbscan', DBSCANStrategy(eps=0.5, min_samples=5)),
            ('meanshift', MeanShiftStrategy(bandwidth=5.0))
        ]
        
        io_handler = IOHandler(self.data_path, self.output_path)
        preprocessor = DataPreprocessor()
        
        df = io_handler.read_csv("test_data.csv")
        
        for algo_name, strategy in algorithms:
            context = ClusteringContext(strategy)
            
            # Process one feature
            df_processed = preprocessor.preprocess_feature(df, 'STD_RTD96')
            df_clustered = context.cluster(df_processed, 'STD_RTD96')
            
            # Check clustering worked
            self.assertIn('cluster_label', df_clustered.columns)
            unique_labels = df_clustered['cluster_label'].unique()
            self.assertGreater(len(unique_labels), 0)


class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error handling."""
    
    def test_empty_dataframe(self):
        """Test handling of empty dataframe."""
        df = pd.DataFrame()
        preprocessor = DataPreprocessor()
        
        # Should handle empty dataframe gracefully
        null_stats = preprocessor.analyze_null_values(df, ['STD_RTD96'])
        self.assertEqual(len(null_stats), 0)
    
    def test_single_value_clustering(self):
        """Test clustering with single unique value."""
        df = pd.DataFrame({
            'taxcode': ['A', 'B', 'C'],
            'STD_RTD96': [5.0, 5.0, 5.0],  # All same value
            'STD_RTD96_normalized': [0.5, 0.5, 0.5]
        })
        
        strategy = KMeansStrategy(n_clusters=2)
        context = ClusteringContext(strategy)
        
        # Should handle gracefully (though results may not be meaningful)
        df_result = context.cluster(df, 'STD_RTD96')
        self.assertIn('cluster_label', df_result.columns)
    
    def test_all_null_feature(self):
        """Test preprocessing feature with all null values."""
        df = pd.DataFrame({
            'taxcode': ['A', 'B', 'C'],
            'STD_RTD96': [np.nan, np.nan, np.nan]
        })
        
        preprocessor = DataPreprocessor(null_handling='skip')
        
        # Should result in empty dataframe after removing nulls
        df_processed = preprocessor.handle_null_values(df, 'STD_RTD96')
        self.assertEqual(len(df_processed), 0)
    
    def test_insufficient_data_for_clustering(self):
        """Test clustering with insufficient data points."""
        df = pd.DataFrame({
            'taxcode': ['A'],
            'STD_RTD96': [5.0]
        })
        
        # K-Means with k > n_samples should raise or handle gracefully
        strategy = KMeansStrategy(n_clusters=3)
        context = ClusteringContext(strategy)
        
        # This might raise an error or adjust k automatically
        # depending on sklearn version
        try:
            df_result = context.cluster(df, 'STD_RTD96')
            # If it doesn't raise, check that it handled it somehow
            self.assertIn('cluster_label', df_result.columns)
        except ValueError:
            # Expected behavior for k > n_samples
            pass


def create_sample_data(output_dir: Path, n_samples: int = 1000):
    """
    Create sample data for testing.
    
    Args:
        output_dir: Directory to save the sample data
        n_samples: Number of samples to generate
    """
    np.random.seed(42)
    
    # Generate realistic enterprise data
    data = {
        'taxcode': [f'01{i:08d}' for i in range(n_samples)],
        'sector_unique_id': np.random.choice(['62010', 'M70200', '47599', 'S1', 'S2'], n_samples),
        'empl_qtty': np.random.randint(5, 500, n_samples),
        'yearreport': np.random.choice([2017, 2018, 2019, 2020, 2021], n_samples),
        'length_report': np.random.choice([5, 12], n_samples, p=[0.3, 0.7])
    }
    
    # Generate financial indicators with realistic distributions
    indicators = [
        'STD_RTD146', 'STD_RTD71', 'STD_RTD96', 'STD_RTD97', 'STD_RTD98',
        'STD_RTD99', 'STD_RTD1', 'STD_RTD72', 'STD_RTD148', 'STD_RTD118',
        'STD_RTD92', 'STD_RTD93', 'STD_RTD94', 'STD_RTD95', 'STD_RTD147'
    ]
    
    for indicator in indicators:
        # Create different distributions for different indicators
        if indicator in ['STD_RTD146', 'STD_RTD147']:
            # FFO ratios - can be negative
            data[indicator] = np.random.normal(0.5, 2, n_samples)
        elif indicator in ['STD_RTD71', 'STD_RTD1']:
            # Debt/Equity ratios - typically positive
            data[indicator] = np.abs(np.random.normal(2, 1, n_samples))
        elif indicator in ['STD_RTD96', 'STD_RTD148']:
            # Debt/EBITDA ratios
            data[indicator] = np.random.normal(5, 3, n_samples)
        elif indicator in ['STD_RTD92', 'STD_RTD93', 'STD_RTD94']:
            # Liquidity ratios - typically between 0 and 3
            data[indicator] = np.abs(np.random.normal(1.5, 0.5, n_samples))
        else:
            # Other ratios
            data[indicator] = np.random.normal(1, 0.5, n_samples)
        
        # Add some nulls randomly (10% of data)
        null_mask = np.random.random(n_samples) < 0.1
        data[indicator][null_mask] = np.nan

def test_clustering():
    """End-to-end test: generate sample data -> preprocess -> cluster -> write & verify outputs."""
    # --- Arrange ---
    temp_dir = tempfile.mkdtemp()
    try:
        data_path = Path(temp_dir) / "data"
        output_path = Path(temp_dir) / "output"
        data_path.mkdir(parents=True, exist_ok=True)

        # Tạo dữ liệu mẫu có 3 chỉ số, có cả null & ngoại lai để kiểm tra pipeline
        rng = np.random.default_rng(123)
        n = 240
        df = pd.DataFrame({
            "taxcode": [f"TAX{i:05d}" for i in range(n)],
            "sector_unique_id": rng.choice(["62010", "M70200", "47599", "S1"], size=n),
            "yearreport": rng.choice([2019, 2020, 2021], size=n, p=[0.3, 0.4, 0.3]),
        })

        # 3 features tiêu biểu có phân bố khác nhau
        # STD_RTD96: 3 cụm rõ (10, 50, 100)
        df["STD_RTD96"] = np.concatenate([
            rng.normal(10, 2, n // 3),
            rng.normal(50, 4, n // 3),
            rng.normal(100, 6, n - 2 * (n // 3)),
        ])
        # STD_RTD71: dương, nhiễu nhẹ
        df["STD_RTD71"] = np.abs(rng.normal(2.0, 0.8, n))
        # STD_RTD146: có thể âm/dương
        df["STD_RTD146"] = rng.normal(0.5, 2.5, n)

        # Rắc 10% null cho mỗi feature + cấy 2 ngoại lai
        for col in ["STD_RTD96", "STD_RTD71", "STD_RTD146"]:
            null_idx = rng.choice(n, size=max(1, n // 10), replace=False)
            df.loc[null_idx, col] = np.nan
        df.loc[:1, "STD_RTD96"] = [1000.0, -1000.0]  # ngoại lai mạnh

        # Ghi file theo đúng tên main() kỳ vọng
        csv_name = "enterprise_data.csv"
        (data_path / csv_name).write_text(df.to_csv(index=False), encoding="utf-8")

        # Cấu hình tối giản cho test
        config = ClusteringConfig(
            data_path=data_path,
            output_path=output_path,
            k=3,
            features=["STD_RTD96", "STD_RTD71", "STD_RTD146"],
            years=[2019, 2020, 2021],
            null_handling="median",
            outlier_handling="iqr",
            algorithm="kmeans",
        )
        config.validate()

        io_handler = IOHandler(config.data_path, config.output_path)
        preprocessor = DataPreprocessor(
            null_handling=config.null_handling,
            outlier_handling=config.outlier_handling,
            outlier_percentile=config.outlier_percentile,
        )
        context = ClusteringContext(KMeansStrategy(n_clusters=config.k))

        # --- Act & Assert (per-feature) ---
        raw = io_handler.read_csv(csv_name)
        self.assertGreater(len(raw), 0, "Input CSV should not be empty")

        for feature in config.features:
            # 1) Preprocess
            df_proc = preprocessor.preprocess_feature(raw, feature, years=config.years)
            self.assertIn(feature, df_proc.columns, f"Missing raw column for {feature}")
            self.assertIn(f"{feature}_normalized", df_proc.columns, f"Missing normalized column for {feature}")
            self.assertGreater(len(df_proc), 0, f"Preprocessed dataframe is empty for {feature}")
            self.assertFalse(df_proc[feature].isna().any(), f"Nulls not handled for {feature}")

            # 2) Cluster
            df_clu = context.cluster(df_proc, feature)
            self.assertIn("cluster_label", df_clu.columns, "cluster_label must be added")
            self.assertEqual(len(df_clu), len(df_proc), "Label count must match preprocessed rows")
            self.assertGreater(len(np.unique(df_clu["cluster_label"].values)), 1, "Should form >1 cluster")

            # 3) Write & verify output
            out_path = io_handler.write_clustering_results(df_clu, feature, config.algorithm)
            self.assertTrue(out_path.exists(), f"Output file not found: {out_path}")

            res = pd.read_csv(out_path)
            # Các cột bắt buộc trong output
            must_have = {"taxcode", "sector_unique_id", feature, f"{feature}_normalized", "cluster_label"}
            self.assertTrue(must_have.issubset(set(res.columns)), f"Output missing columns for {feature}")

        # --- Smoke check với thuật toán khác để đảm bảo Strategy hoạt động ---
        # DBSCAN
        context.set_strategy(DBSCANStrategy(eps=0.5, min_samples=5))
        df_proc_db = preprocessor.preprocess_feature(raw, "STD_RTD96", years=config.years)
        df_clu_db = context.cluster(df_proc_db, "STD_RTD96")
        self.assertIn("cluster_label", df_clu_db.columns)
        self.assertEqual(len(df_clu_db), len(df_proc_db))

        # MeanShift
        context.set_strategy(MeanShiftStrategy(bandwidth=2.5))
        df_proc_ms = preprocessor.preprocess_feature(raw, "STD_RTD71", years=config.years)
        df_clu_ms = context.cluster(df_proc_ms, "STD_RTD71")
        self.assertIn("cluster_label", df_clu_ms.columns)
        self.assertEqual(len(df_clu_ms), len(df_proc_ms))

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

# ---- append to end of test_clustering.py ----
class TestRunAll(unittest.TestCase):
    """Wrapper để unittest thu thập và gọi hàm test_clustering() ở mức module."""
    def test__invoke_test_clustering(self):
        # Hack an toàn: đưa self (TestCase) vào scope global để hàm test_clustering() dùng self.assert*
        globals()['self'] = self
        try:
            test_clustering()
        finally:
            globals().pop('self', None)

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    unittest.main(verbosity=2)
