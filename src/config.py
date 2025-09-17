"""Configuration module for enterprise clustering system."""

from dataclasses import dataclass, field
from typing import List, Optional, Literal
from pathlib import Path
import json


@dataclass
class ClusteringConfig:
    """Configuration class for clustering parameters."""

    # Paths
    data_path: Path = field(default_factory=lambda: Path("./data/"))
    output_path: Path = field(default_factory=lambda: Path("./output/"))

    # Clustering parameters
    k: int = 8  # Number of clusters

    # Fields to cluster
    features: List[str] = field(default_factory=lambda: [
        "STD_RTD146",  # FFO / Nợ vay
        "STD_RTD71",   # Hệ số Nợ vay/Vốn CSH - PTC
        "STD_RTD96",   # Tổng nợ vay thuần/EBITDA
        "STD_RTD97",   # EBITDA/Chi phí lãi vay
        "STD_RTD98",   # CFO/Tổng nợ vay
        "STD_RTD99",   # Lợi nhuận hoạt động/Lãi vay
        "STD_RTD1",    # Tổng tài sản/Vốn chủ sở hữu
        "STD_RTD72",   # Hệ số EBIT/Nợ vay
        "STD_RTD148",  # Tổng nợ vay/EBITDA
        "STD_RTD118",  # Thanh khoản - Dòng tiền
        "STD_RTD92",   # Chỉ số thanh toán ngắn hạn
        "STD_RTD93",   # Chỉ số thanh toán nhanh
        "STD_RTD94",   # Chỉ số thanh toán tức thời
        "STD_RTD95",   # CFO/Nợ ngắn hạn
        "STD_RTD147"   # (FFO + Cash)/Nợ vay ngắn hạn
    ])

    # Years to analyze
    years: List[int] = field(default_factory=lambda: [2023, 2024])

    # NEW: Bật/tắt chuẩn hóa MinMax
    normalize: bool = False

    # Preprocessing parameters
    null_handling: Literal["none", "skip", "median"] = "skip"
    outlier_handling: Literal["none", "iqr", "percentile"] = "iqr"
    outlier_percentile: float = 5.0  # For percentile method

    # Clustering algorithm
    algorithm: Literal["kmeans", "dbscan", "meanshift"] = "kmeans"

    # DBSCAN specific parameters
    dbscan_eps: float = 0.3
    dbscan_min_samples: int = 5

    # Mean Shift specific parameters
    meanshift_bandwidth: Optional[float] = None

    def validate(self) -> None:
        """Validate configuration parameters."""
        if self.k <= 0:
            raise ValueError("Number of clusters (k) must be positive")
        if not self.features:
            raise ValueError("At least one feature must be specified for clustering")
        if not self.years:
            raise ValueError("At least one year must be specified for analysis")
        if self.outlier_percentile <= 0 or self.outlier_percentile >= 50:
            raise ValueError("Outlier percentile must be between 0 and 50")

    def save(self, filepath: Path) -> None:
        """Save configuration to JSON file."""
        config_dict = {
            "data_path": str(self.data_path),
            "output_path": str(self.output_path),
            "k": self.k,
            "features": self.features,
            "years": self.years,
            "normalize": self.normalize,
            "null_handling": self.null_handling,
            "outlier_handling": self.outlier_handling,
            "outlier_percentile": self.outlier_percentile,
            "algorithm": self.algorithm,
            "dbscan_eps": self.dbscan_eps,
            "dbscan_min_samples": self.dbscan_min_samples,
            "meanshift_bandwidth": self.meanshift_bandwidth
        }
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, filepath: Path) -> 'ClusteringConfig':
        """Load configuration from JSON file."""
        with open(filepath, 'r', encoding='utf-8') as f:
            config_dict = json.load(f)
        # Giữ tương thích khi file cũ chưa có khóa "normalize"
        if "normalize" not in config_dict:
            config_dict["normalize"] = True
        config_dict["data_path"] = Path(config_dict["data_path"])
        config_dict["output_path"] = Path(config_dict["output_path"])
        return cls(**config_dict)
