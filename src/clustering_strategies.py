"""Clustering strategies using Strategy pattern."""

from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN, MeanShift
from sklearn.preprocessing import StandardScaler
from typing import Optional, Dict, Any
import logging


class ClusteringStrategy(ABC):
    """Abstract base class for clustering strategies."""
    
    def __init__(self):
        """Initialize clustering strategy."""
        self.logger = logging.getLogger(__name__)
        self.model = None
        self.labels_ = None
    
    @abstractmethod
    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """
        Fit the clustering model and predict labels.
        
        Args:
            X: Input data (n_samples, 1) for 1D clustering
            
        Returns:
            Cluster labels
        """
        pass
    
    @abstractmethod
    def get_params(self) -> Dict[str, Any]:
        """Get parameters of the clustering algorithm."""
        pass
    
    def get_cluster_centers(self) -> Optional[np.ndarray]:
        """Get cluster centers if available."""
        if hasattr(self.model, 'cluster_centers_'):
            return self.model.cluster_centers_
        return None
    
    def get_n_clusters(self) -> int:
        """Get number of clusters."""
        if self.labels_ is not None:
            return len(np.unique(self.labels_))
        return 0


class KMeansStrategy(ClusteringStrategy):
    """K-Means clustering strategy for 1D data."""
    
    def __init__(self, n_clusters: int = 3, random_state: int = 42):
        """
        Initialize K-Means strategy.
        
        Args:
            n_clusters: Number of clusters
            random_state: Random state for reproducibility
        """
        super().__init__()
        self.n_clusters = n_clusters
        self.random_state = random_state
    
    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """
        Fit K-Means and predict labels.
        
        For 1D clustering, we use absolute difference as distance.
        """
        # Reshape if needed
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        # Initialize and fit K-Means
        self.model = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10
        )
        
        self.labels_ = self.model.fit_predict(X)
        
        self.logger.info(
            f"K-Means clustering completed: {self.n_clusters} clusters, "
            f"inertia: {self.model.inertia_:.4f}"
        )
        
        return self.labels_
    
    def get_params(self) -> Dict[str, Any]:
        """Get K-Means parameters."""
        return {
            "algorithm": "kmeans",
            "n_clusters": self.n_clusters,
            "random_state": self.random_state
        }


class DBSCANStrategy(ClusteringStrategy):
    """DBSCAN clustering strategy."""
    
    def __init__(self, eps: float = 0.3, min_samples: int = 5):
        """
        Initialize DBSCAN strategy.
        
        Args:
            eps: Maximum distance between samples
            min_samples: Minimum samples in a neighborhood
        """
        super().__init__()
        self.eps = eps
        self.min_samples = min_samples
    
    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit DBSCAN and predict labels."""
        # Reshape if needed
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        # Standardize for DBSCAN
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Initialize and fit DBSCAN
        self.model = DBSCAN(
            eps=self.eps,
            min_samples=self.min_samples
        )
        
        self.labels_ = self.model.fit_predict(X_scaled)
        
        n_clusters = len(set(self.labels_)) - (1 if -1 in self.labels_ else 0)
        n_noise = list(self.labels_).count(-1)
        
        self.logger.info(
            f"DBSCAN clustering completed: {n_clusters} clusters, "
            f"{n_noise} noise points"
        )
        
        return self.labels_
    
    def get_params(self) -> Dict[str, Any]:
        """Get DBSCAN parameters."""
        return {
            "algorithm": "dbscan",
            "eps": self.eps,
            "min_samples": self.min_samples
        }


class MeanShiftStrategy(ClusteringStrategy):
    """Mean Shift clustering strategy."""
    
    def __init__(self, bandwidth: Optional[float] = None):
        """
        Initialize Mean Shift strategy.
        
        Args:
            bandwidth: Bandwidth for the kernel (None for automatic)
        """
        super().__init__()
        self.bandwidth = bandwidth
    
    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit Mean Shift and predict labels."""
        # Reshape if needed
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        
        # Initialize and fit Mean Shift
        self.model = MeanShift(bandwidth=self.bandwidth)
        
        self.labels_ = self.model.fit_predict(X)
        
        n_clusters = len(np.unique(self.labels_))
        
        self.logger.info(
            f"Mean Shift clustering completed: {n_clusters} clusters"
        )
        
        return self.labels_
    
    def get_params(self) -> Dict[str, Any]:
        """Get Mean Shift parameters."""
        return {
            "algorithm": "meanshift",
            "bandwidth": self.bandwidth
        }


class ClusteringContext:
    """Context class for clustering strategy."""
    
    def __init__(self, strategy: ClusteringStrategy):
        """
        Initialize clustering context.
        
        Args:
            strategy: Clustering strategy to use
        """
        self.strategy = strategy
        self.logger = logging.getLogger(__name__)
    
    def set_strategy(self, strategy: ClusteringStrategy) -> None:
        """Change clustering strategy."""
        self.strategy = strategy
        self.logger.info(f"Changed strategy to {strategy.__class__.__name__}")
    
    def cluster(self, df: pd.DataFrame, feature: str) -> pd.DataFrame:
        """
        Perform clustering on a single feature.
        
        Args:
            df: Input dataframe
            feature: Feature to cluster (normalized version will be used)
            
        Returns:
            DataFrame with cluster labels
        """
        df = df.copy()
        
        # Use normalized feature if available
        feature_col = f"{feature}_normalized" if f"{feature}_normalized" in df.columns else feature
        
        # Get values
        X = df[feature_col].values
        
        # Perform clustering
        labels = self.strategy.fit_predict(X)
        
        # Add labels to dataframe
        df['cluster_label'] = labels
        
        # Log cluster distribution
        unique_labels, counts = np.unique(labels, return_counts=True)
        for label, count in zip(unique_labels, counts):
            self.logger.info(f"Cluster {label}: {count} samples")
        
        return df