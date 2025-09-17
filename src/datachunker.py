"""Data chunking module for grouping and saving data by cluster labels."""

import pandas as pd
from pathlib import Path
from typing import Dict, List
import logging
from io_handler import IOHandler


class DataChunker:
    """Handler for chunking data by cluster labels and saving to organized directories."""
    
    def __init__(self, data_path: str = "./data/clustering_result_field", output_base_path: str = "./data/chunking"):
        """
        Initialize DataChunker.
        
        Args:
            data_path: Path to directory containing CSV files
            output_base_path: Base path for chunked output files
        """
        self.data_path = Path(data_path)
        self.output_base_path = Path(output_base_path)
        self.logger = logging.getLogger(__name__)
        
        # Create base output directory if it doesn't exist
        self.output_base_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize IO handler for reading files
        self.io_handler = IOHandler(data_path=self.data_path, output_path=self.output_base_path)
    def chunk_single_file(self, filename: str) -> Dict[str, int]:
        """
        Process a single CSV file and chunk it by cluster_label.
        
        Args:
            filename: Name of the CSV file to process
            
        Returns:
            Dictionary with statistics about chunked files
            
        Raises:
            ValueError: If cluster_label column is missing
            FileNotFoundError: If input file doesn't exist
        """
        self.logger.info(f"Processing file: {filename}")
        
        # Read the CSV file with automatic separator detection
        try:
            # Try comma separator first
            df = self.io_handler.read_csv(filename, sep=',')
            
            # If cluster_label column doesn't exist, try tab separator
            if 'cluster_label' not in df.columns or df.shape[1] <= 1:
                df = self.io_handler.read_csv(filename, sep='\t')
                
        except FileNotFoundError as e:
            self.logger.error(f"File not found: {filename}")
            raise e
        
        # Check if cluster_label column exists
        if 'cluster_label' not in df.columns:
            raise ValueError(f"Column 'cluster_label' not found in {filename}. Available columns: {list(df.columns)}")
        
         # Thêm cột years = 2024 cho tất cả các dòng
        df['yearreport'] = 2024
         

        # Extract base filename without extension
        base_filename = Path(filename).stem
        df['sector_unique_id'] = base_filename
        # Group by cluster_label and save each group
        grouped = df.groupby('cluster_label')
        chunk_stats = {}
        
        for label, group_df in grouped:
            # Create output filename: nganh{filename}_label{label}.csv
            output_filename = f"nganh{base_filename}_label{label}.csv"
            output_filepath = self.output_base_path / output_filename
            
            # Save the group to CSV with comma separator
            group_df.to_csv(output_filepath, index=False, encoding='utf-8', sep=',')
            
            chunk_stats[str(label)] = len(group_df)
            self.logger.info(f"Saved {len(group_df)} rows to {output_filepath}")
        
        self.logger.info(f"Completed chunking for {filename}. Created {len(chunk_stats)} chunks.")
        return chunk_stats
    
    def chunk_all_files(self) -> Dict[str, Dict[str, int]]:
        """
        Process all CSV files in the data directory.
        
        Returns:
            Dictionary with statistics for all processed files
        """
        self.logger.info("Starting to chunk all CSV files in data directory")
        
        # Get list of all CSV files
        csv_files = self.io_handler.list_csv_files()
        
        if not csv_files:
            self.logger.warning("No CSV files found in data directory")
            return {}
        
        self.logger.info(f"Found {len(csv_files)} CSV files to process: {csv_files}")
        
        all_stats = {}
        successful_files = 0
        
        for filename in csv_files:
            try:
                chunk_stats = self.chunk_single_file(filename)
                all_stats[filename] = chunk_stats
                successful_files += 1
            except Exception as e:
                self.logger.error(f"Error processing {filename}: {e}")
                all_stats[filename] = {"error": str(e)}
        
        self.logger.info(f"Chunking completed. Successfully processed {successful_files}/{len(csv_files)} files.")
        return all_stats
    
    def get_chunk_summary(self, stats: Dict[str, Dict[str, int]]) -> None:
        """
        Print a summary of chunking results.
        
        Args:
            stats: Statistics dictionary from chunk_all_files()
        """
        print("\n" + "="*60)
        print("CHUNKING SUMMARY")
        print("="*60)
        
        for filename, file_stats in stats.items():
            print(f"\nFile: {filename}")
            if "error" in file_stats:
                print(f"  ❌ Error: {file_stats['error']}")
            else:
                total_rows = sum(file_stats.values())
                print(f"  ✅ Total rows: {total_rows}")
                print(f"  📊 Chunks created: {len(file_stats)}")
                for label, count in file_stats.items():
                    print(f"    - Label {label}: {count} rows")
        
        print("\n" + "="*60)


def main():
    """Main function to run the data chunking process."""
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    logger = logging.getLogger(__name__)
    logger.info("Starting data chunking process")
    
    try:
        # Initialize DataChunker
        chunker = DataChunker(
            data_path="./data/clustering_result_field",
            output_base_path="./data/chunking"
        )
        
        # Process all CSV files
        stats = chunker.chunk_all_files()
        
        # Display summary
        chunker.get_chunk_summary(stats)
        
        logger.info("Data chunking process completed successfully")
        
    except Exception as e:
        logger.error(f"Error in main process: {e}")
        raise


if __name__ == "__main__":
    main()