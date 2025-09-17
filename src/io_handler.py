"""IO handling module for reading and writing data."""

import pandas as pd
from pathlib import Path
from typing import List, Optional
import logging


class IOHandler:
    """Handler for input/output operations."""
    
    def __init__(self, data_path: Path, output_path: Path):
        """
        Initialize IO handler.
        
        Args:
            data_path: Path to data directory
            output_path: Path to output directory
        """
        self.data_path = Path(data_path)
        self.output_path = Path(output_path)
        self.logger = logging.getLogger(__name__)
        
        # Create output directory if it doesn't exist
        self.output_path.mkdir(parents=True, exist_ok=True)
    
    def read_csv(self, filename: str, sep: str = '\t') -> pd.DataFrame:
        """
        Read CSV file from data directory.
        
        Args:
            filename: Name of the CSV file
            sep: Separator to use for parsing (default: '\t')
            
        Returns:
            DataFrame with the data
            
        Raises:
            FileNotFoundError: If file doesn't exist
            pd.errors.EmptyDataError: If file is empty
        """
        filepath = self.data_path / filename
        
        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        
        try:
            df = pd.read_csv(filepath, sep=sep, encoding='utf-8')
            self.logger.info(f"Successfully read {len(df)} rows from {filename}")
            return df
        except pd.errors.EmptyDataError:
            raise pd.errors.EmptyDataError(f"File is empty: {filepath}")
        except Exception as e:
            self.logger.error(f"Error reading file {filepath}: {e}")
            raise
    
    def write_clustering_results(
        self,
        df: pd.DataFrame,
        dataset_name: str
    ) -> Path:
        """
        Write clustering results to CSV file.
        
        Args:
            df: DataFrame with clustering results for all features
            dataset_name: Name of the input dataset (without .csv extension)
            
        Returns:
            Path to the output file
        """
        # Create filename
        filename = f"result_{dataset_name}.csv"
        filepath = self.output_path / filename
        
        # Save to CSV
        df.to_csv(filepath, index=False, encoding='utf-8', sep=',')
        self.logger.info(f"Saved clustering results to {filepath}")
        
        return filepath
    
    def list_csv_files(self) -> List[str]:
        """
        List all CSV files in the data directory.
        
        Returns:
            List of CSV filenames
        """
        csv_files = list(self.data_path.glob("*.csv"))
        return [f.name for f in csv_files]
