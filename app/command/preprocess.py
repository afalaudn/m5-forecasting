"""Data Preprocessing Command - CLI untuk memproses data"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.services.FeatureService import FeatureEngineer


def main():
    parser = argparse.ArgumentParser(description="Preprocess M5 data and create features")
    parser.add_argument(
        "--sample", "-s",
        type=int,
        default=None,
        help="Number of items to sample (for testing)"
    )
    parser.add_argument(
        "--valid-days",
        type=int,
        default=28,
        help="Number of days for validation set"
    )
    parser.add_argument(
        "--test-days", 
        type=int,
        default=28,
        help="Number of days for test set"
    )
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("M5 Feature Engineering Pipeline")
    print("=" * 50)
    
    # Initialize feature engineer
    fe = FeatureEngineer()
    
    # Create features
    df = fe.create_features(sample_size=args.sample)
    
    # Split data
    print("\nSplitting data...")
    train_df, valid_df, test_df = fe.train_test_split(
        df, 
        valid_days=args.valid_days,
        test_days=args.test_days
    )
    
    # Save processed data
    print("\nSaving processed data...")
    fe.save_processed_data(train_df, valid_df, test_df)
    
    print("\n" + "=" * 50)
    print("Feature engineering complete!")
    print("=" * 50)
    
    # Print feature summary
    print(f"\nFeatures created: {len(df.columns)}")
    print(f"Columns: {list(df.columns)}")


if __name__ == "__main__":
    main()
