"""Data preprocessing module."""

import pandas as pd
import numpy as np
from typing import List, Optional, Tuple
from sklearn.preprocessing import MinMaxScaler
import logging


class DataPreprocessor:
    """Preprocessor for enterprise data."""
    
    def __init__(
        self,
        null_handling: str = "skip",
        outlier_handling: str = "iqr",
        outlier_percentile: float = 5.0,
        normalize: bool = True
    ):
        

        self.logger = logging.getLogger(__name__)
        self.null_handling = null_handling
        self.outlier_handling = outlier_handling
        self.outlier_percentile = outlier_percentile
        self.normalize = normalize
        self.scaler = MinMaxScaler()

    
    def filter_by_years(
        self,
        df: pd.DataFrame,
        years: List[int],
        year_column: str = "yearreport"
    ) -> pd.DataFrame:
        """
        Filter dataframe by specified years.
        
        Args:
            df: Input dataframe
            years: List of years to keep
            year_column: Name of the year column
            
        Returns:
            Filtered dataframe
        """
        if year_column not in df.columns:
            self.logger.warning(f"Year column '{year_column}' not found in dataframe")
            return df
        
        df_filtered = df[df[year_column].isin(years)].copy()
        self.logger.info(f"Filtered data from {len(df)} to {len(df_filtered)} rows")
        
        return df_filtered
    def preprocess_all_features(
        self,
        df: pd.DataFrame,
        features: List[str],
        years: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        Pipeline toàn cục: filter years -> xử lý null (toàn bộ) -> clip ngoại lai -> (tùy chọn) chuẩn hóa.
        Chỉ drop dòng vì lý do: (1) ngoài years, hoặc (2) all-null across features khi null_handling='skip'.
        """
        df_proc = df.copy()

        # 1) Lọc theo years (an toàn nếu thiếu cột năm)
        if years:
            df_proc = self.filter_by_years(df_proc, years)

        # 2) Xác định features hợp lệ
        use_feats = [f for f in features if f in df_proc.columns]
        if not use_feats:
            self.logger.warning("No valid features present after year filtering.")
            return df_proc

        # 3) Xử lý null (toàn bộ)
        if self.null_handling == "skip":
            before = len(df_proc)
            mask_any = df_proc[use_feats].notna().any(axis=1)
            df_proc = df_proc[mask_any].copy()
            self.logger.info(f"Null handling (skip): removed {before - len(df_proc)} rows with all-null features")
        elif self.null_handling == "median":
            for f in use_feats:
                med = df_proc[f].median()
                df_proc[f] = df_proc[f].fillna(med)
                self.logger.info(f"Filled nulls in {f} with median {med:.4f}")
        # 'none' -> không làm gì

        # 4) Clip ngoại lai cho từng feature (không drop dòng)
        df_proc = self.handle_outliers_all(df_proc, use_feats)

        # 5) (Tuỳ chọn) Chuẩn hóa MinMax -> tạo {feature}_normalized
        if self.normalize:
            df_proc = self.normalize_all_features(df_proc, use_feats)
        else:
            self.logger.info("Normalization disabled by config. Skipping MinMax scaling.")

        return df_proc



    def handle_outliers_all(self, df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
        df = df.copy()
        for f in features:
            s = df[f]
            if self.outlier_handling == "none" or s.dropna().empty:
                continue

            if self.outlier_handling == "iqr":
                Q1 = s.quantile(0.25)
                Q3 = s.quantile(0.75)
                IQR = Q3 - Q1
                lower = Q1 - 1.5 * IQR
                upper = Q3 + 1.5 * IQR
            elif self.outlier_handling == "percentile":
                lower = s.quantile(self.outlier_percentile / 100)
                upper = s.quantile(1 - self.outlier_percentile / 100)
            else:
                continue

            s_clip = s.clip(lower, upper)
            num = int((s != s_clip).sum())
            df[f] = s_clip
            self.logger.info(f"Outliers clipped in {f}: {num} values to [{lower:.4f}, {upper:.4f}]")
        return df



    def normalize_all_features(self, df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
        df = df.copy()
        for f in features:
            mask = df[f].notna()
            norm_col = f"{f}_normalized"

            if mask.any():
                values = df.loc[mask, f].values.reshape(-1, 1)
                scaled = self.scaler.fit_transform(values).flatten()
                out = np.full(shape=len(df), fill_value=np.nan, dtype=float)
                out[mask.values] = scaled
                df[norm_col] = out
                self.logger.info(f"Normalized {f}: min={float(np.nanmin(out)):.4f}, max={float(np.nanmax(out)):.4f}")
            else:
                df[norm_col] = np.nan
                self.logger.info(f"Normalized {f}: all values are NaN, output NaN")
        return df


    
    
    def analyze_null_values(self, df: pd.DataFrame, features: List[str]) -> pd.DataFrame:
        """
        Analyze null values in specified features.
        
        Args:
            df: Input dataframe
            features: List of features to analyze
            
        Returns:
            DataFrame with null statistics
        """
        null_stats = []
        
        for feature in features:
            if feature in df.columns:
                total = len(df)
                null_count = df[feature].isnull().sum()
                null_percent = (null_count / total) * 100
                
                null_stats.append({
                    'feature': feature,
                    'total_records': total,
                    'null_count': null_count,
                    'null_percentage': null_percent
                })
                
                self.logger.info(f"{feature}: {null_percent:.2f}% null values")
        
        return pd.DataFrame(null_stats)
    
    def handle_null_values(
        self,
        df: pd.DataFrame,
        feature: str
    ) -> pd.DataFrame:
        """
        Handle null values according to configuration.
        
        Args:
            df: Input dataframe
            feature: Feature to process
            
        Returns:
            Processed dataframe
        """
        df = df.copy()
        
        if self.null_handling == "none":
            return df
        elif self.null_handling == "skip":
            df = df[df[feature].notna()].copy()
            self.logger.info(f"Removed rows with null values in {feature}")
        elif self.null_handling == "median":
            median_value = df[feature].median()
            df[feature] = df[feature].fillna(median_value)
            self.logger.info(f"Filled null values in {feature} with median: {median_value:.4f}")
        
        return df
    
    def handle_outliers(
        self,
        df: pd.DataFrame,
        feature: str
    ) -> pd.DataFrame:
        """
        Handle outliers according to configuration.
        
        Args:
            df: Input dataframe
            feature: Feature to process
            
        Returns:
            Processed dataframe
        """
        df = df.copy()
        
        if self.outlier_handling == "none":
            return df
        
        if self.outlier_handling == "iqr":
            Q1 = df[feature].quantile(0.25)
            Q3 = df[feature].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
        elif self.outlier_handling == "percentile":
            lower_bound = df[feature].quantile(self.outlier_percentile / 100)
            upper_bound = df[feature].quantile(1 - self.outlier_percentile / 100)
        
        # Remove outliers
        initial_count = len(df)
        df = df[(df[feature] >= lower_bound) & (df[feature] <= upper_bound)].copy()
        removed_count = initial_count - len(df)
        
        self.logger.info(
            f"Removed {removed_count} outliers from {feature} "
            f"(bounds: [{lower_bound:.4f}, {upper_bound:.4f}])"
        )
        
        return df
    
    def normalize_feature(
        self,
        df: pd.DataFrame,
        feature: str
    ) -> pd.DataFrame:
        """
        Normalize feature to [0, 1] range using MinMaxScaler.
        
        Args:
            df: Input dataframe
            feature: Feature to normalize
            
        Returns:
            DataFrame with normalized feature
        """
        df = df.copy()
        
        # Create normalized column name
        normalized_col = f"{feature}_normalized"
        
        # Reshape for sklearn
        values = df[feature].values.reshape(-1, 1)
        
        # Fit and transform
        normalized_values = self.scaler.fit_transform(values)
        
        # Add to dataframe
        df[normalized_col] = normalized_values.flatten()
        
        self.logger.info(
            f"Normalized {feature} to range "
            f"[{normalized_values.min():.4f}, {normalized_values.max():.4f}]"
        )
        
        return df
    
    def preprocess_feature(
        self,
        df: pd.DataFrame,
        feature: str,
        years: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        Complete preprocessing pipeline for a single feature.
        
        Args:
            df: Input dataframe
            feature: Feature to preprocess
            years: Years to filter (optional)
            
        Returns:
            Preprocessed dataframe
        """
        # Check if feature exists
        if feature not in df.columns:
            raise ValueError(f"Feature '{feature}' not found in dataframe")
        
        # Filter by years if specified
        if years:
            df = self.filter_by_years(df, years)
        
        # Handle null values
        df = self.handle_null_values(df, feature)
        
        # Handle outliers
        df = self.handle_outliers(df, feature)
        
        # Normalize
        df = self.normalize_feature(df, feature)
        
        return df