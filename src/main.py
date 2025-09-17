"""Main module for enterprise clustering system."""

import logging
from pathlib import Path
from typing import List, Optional
import pandas as pd

from config import ClusteringConfig
from io_handler import IOHandler
from preprocessing import DataPreprocessor
from clustering_strategies import (
    ClusteringContext,
    KMeansStrategy,
    DBSCANStrategy,
    MeanShiftStrategy
)

DEFAULT_DATASET = "ratio.csv" # thay doi file data o day

def setup_logging(level: int = logging.INFO) -> None:
    """Setup logging configuration."""
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def get_clustering_strategy(config: ClusteringConfig):
    """
    Get clustering strategy based on configuration.
    
    Args:
        config: Clustering configuration
        
    Returns:
        Clustering strategy instance
    """
    if config.algorithm == "kmeans":
        return KMeansStrategy(n_clusters=config.k)
    elif config.algorithm == "dbscan":
        return DBSCANStrategy(
            eps=config.dbscan_eps,
            min_samples=config.dbscan_min_samples
        )
    elif config.algorithm == "meanshift":
        return MeanShiftStrategy(bandwidth=config.meanshift_bandwidth)
    else:
        raise ValueError(f"Unknown algorithm: {config.algorithm}")


def process_feature(
    df: pd.DataFrame,
    feature: str,
    config: ClusteringConfig,
    preprocessor: DataPreprocessor,
    clustering_context: ClusteringContext,
    io_handler: IOHandler
) -> pd.DataFrame:
    """
    Process a single feature through the entire pipeline and return only used rows.
    """
    logger = logging.getLogger(__name__)
    try:
        logger.info("\n" + "="*50)
        logger.info(f"Processing feature: {feature}")
        logger.info("="*50)

        # Preprocess the feature (filter years, handle nulls/outliers, normalize)
        df_processed = preprocessor.preprocess_feature(
            df=df,
            feature=feature,
            years=config.years
        )

        # Perform clustering
        df_clustered = clustering_context.cluster(
            df=df_processed,
            feature=feature
        )

        logger.info(f"Successfully processed {feature}")
        # Không lưu ở đây — trả về để caller hợp nhất & lưu một lần
        return df_clustered

    except Exception as e:
        logger.error(f"Error processing feature {feature}: {e}")
        raise

    


def main(
    data_file: str = DEFAULT_DATASET,
    config_path: Optional[Path] = None
) -> None:
    """Main function to run the clustering pipeline."""
    # Setup logging
    setup_logging()
    logger = logging.getLogger(__name__)
    logger.info("Starting Enterprise Clustering System")

    # Load or create configuration
    if config_path and config_path.exists():
        config = ClusteringConfig.load(config_path)
        logger.info(f"Loaded configuration from {config_path}")
    else:
        config = ClusteringConfig()
        logger.info("Using default configuration")

    # Validate configuration
    config.validate()

    # Initialize components
    io_handler = IOHandler(
        data_path=config.data_path,
        output_path=config.output_path
    )

    preprocessor = DataPreprocessor(
        null_handling=config.null_handling,
        outlier_handling=config.outlier_handling,
        outlier_percentile=config.outlier_percentile,
        normalize=config.normalize
    )

    # Strategy
    strategy = get_clustering_strategy(config)
    clustering_context = ClusteringContext(strategy)

    # Read data (CSV phẩy)
    logger.info(f"Reading data from {data_file}")
    df = io_handler.read_csv(data_file, sep='\t')
    logger.info(f"Loaded {len(df)} records with {len(df.columns)} columns")

    # Features
    available_features = [f for f in config.features if f in df.columns]
    if not available_features:
        raise ValueError("No valid features found in the dataframe")
    if miss := [f for f in config.features if f not in df.columns]:
        logger.warning(f"Missing features: {miss}")

    # Phân tích null (optional)
    null_stats = preprocessor.analyze_null_values(df, available_features)
    print("\nNull Value Analysis:")
    print(null_stats.to_string(index=False))

    # === PREPROCESS TOÀN BỘ FEATURES ===
    df_pre = preprocessor.preprocess_all_features(
        df=df,
        features=available_features,
        years=config.years
    )

    # Base output: chỉ DN còn sau filter years & null-handling 'skip'
    base_cols = [c for c in ["taxcode", "sector_unique_id"] if c in df_pre.columns]
    df_result = df_pre[base_cols].copy()

    # Copy raw & normalized (nếu có)
    for feature in available_features:
        if feature in df_pre.columns:
            df_result[feature] = df_pre[feature]
        norm_col = f"{feature}_normalized"
        if norm_col in df_pre.columns:
            df_result[norm_col] = df_pre[norm_col]

    # === CLUSTER PER FEATURE ===
    for feature in available_features:
        norm_col = f"{feature}_normalized"
        feature_col = norm_col if (config.normalize and norm_col in df_pre.columns) else feature

        if feature_col not in df_pre.columns:
            logger.warning(f"Feature column not found for clustering: {feature}")
            df_result[f"label_{feature}"] = pd.NA
            continue

        df_sub = df_pre[df_pre[feature_col].notna()][[feature_col]].copy()
        if df_sub.empty:
            logger.warning(f"No data available to cluster for feature {feature}.")
            df_result[f"label_{feature}"] = pd.NA
            continue

        # Cluster; strategy sẽ tự dùng normalized nếu có
        clustered = clustering_context.cluster(df=df_sub, feature=feature)

        # Gán nhãn về df_result theo index
        df_result[f"label_{feature}"] = pd.NA
        df_result.loc[clustered.index, f"label_{feature}"] = clustered["cluster_label"]

    # Save
    dataset_name = Path(data_file).stem
    output_file = io_handler.write_clustering_results(df_result, dataset_name)
    logger.info(f"All features processed. Results saved to: {output_file}")




def run_all_datasets(config_path: Optional[Path] = None):
    """Run clustering pipeline for all datasets in ./data/chunking/ directory."""
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)

    # Paths
    data_path = Path("./data/chunking")
    output_path = Path("./results/")

    # Config
    if config_path and config_path.exists():
        config = ClusteringConfig.load(config_path)
        logger.info(f"Loaded configuration from {config_path}")
    else:
        config = ClusteringConfig()
        logger.info("Using default configuration")
    config.validate()

    # IO & components
    io_handler = IOHandler(data_path=data_path, output_path=output_path)
    preprocessor = DataPreprocessor(
        null_handling=config.null_handling,
        outlier_handling=config.outlier_handling,
        outlier_percentile=config.outlier_percentile,
        normalize=config.normalize
    )
    strategy = get_clustering_strategy(config)
    clustering_context = ClusteringContext(strategy)

    # Files
    csv_files = io_handler.list_csv_files()
    if not csv_files:
        logger.warning("No CSV files found in ./data/chunking/ directory")
        return
    logger.info(f"Found {len(csv_files)} datasets to process: {csv_files}")

    successful = 0

    for filename in csv_files:
        try:
            logger.info("="*60)
            logger.info(f"Processing dataset: {filename}")
            logger.info("="*60)

            df = io_handler.read_csv(filename, sep=',')
            logger.info(f"Loaded dataset with {len(df)} rows and {len(df.columns)} columns")

            available_features = [c for c in df.columns if c.startswith("STD_RTD")]
            if not available_features:
                logger.warning(f"No STD_RTD features found in {filename}. Skipping.")
                continue

            # Preprocess all-features
            df_pre = preprocessor.preprocess_all_features(
                df=df,
                features=available_features,
                years=config.years
            )

            # Base output
            base_cols = [c for c in ["taxcode", "sector_unique_id"] if c in df_pre.columns]
            df_result = df_pre[base_cols].copy()

            # Copy raw & normalized (nếu có)
            for feature in available_features:
                if feature in df_pre.columns:
                    df_result[feature] = df_pre[feature]
                norm_col = f"{feature}_normalized"
                if norm_col in df_pre.columns:
                    df_result[norm_col] = df_pre[norm_col]

            # Cluster per feature
            for feature in available_features:
                norm_col = f"{feature}_normalized"
                feature_col = norm_col if (config.normalize and norm_col in df_pre.columns) else feature

                if feature_col not in df_pre.columns:
                    logger.warning(f"Feature column not found for clustering: {feature} in {filename}")
                    df_result[f"label_{feature}"] = pd.NA
                    continue

                df_sub = df_pre[df_pre[feature_col].notna()][[feature_col]].copy()
                if df_sub.empty:
                    logger.warning(f"No data available to cluster for feature {feature} in {filename}.")
                    df_result[f"label_{feature}"] = pd.NA
                    continue

                clustered = clustering_context.cluster(df=df_sub, feature=feature)
                df_result[f"label_{feature}"] = pd.NA
                df_result.loc[clustered.index, f"label_{feature}"] = clustered["cluster_label"]

            dataset_name = Path(filename).stem
            output_file = io_handler.write_clustering_results(df_result, dataset_name)
            logger.info(f"✅ Dataset {filename} processed successfully. Results saved to: {output_file}")
            successful += 1

        except Exception as e:
            logger.error(f"❌ Error processing dataset {filename}: {e}")
            continue

    logger.info("="*60)
    logger.info(f"PROCESSING COMPLETED — Successfully processed: {successful}/{len(csv_files)} datasets")
    logger.info("="*60)



if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--all":
        # Run for all datasets in chunking directory
        print("Running for all datasets in chunking directory")
        run_all_datasets()
    else:
        # Run for single file (existing main function)
        print("Running for single file")
        main()