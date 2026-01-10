"""Train Model Command - CLI untuk training model"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.services.ModelService import ModelTrainer


def main():
    parser = argparse.ArgumentParser(description="Train demand forecasting model")
    parser.add_argument(
        "--num-rounds",
        type=int,
        default=1000,
        help="Maximum number of boosting rounds"
    )
    parser.add_argument(
        "--early-stopping",
        type=int,
        default=50,
        help="Early stopping patience"
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable MLflow logging"
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="lightgbm_model.pkl",
        help="Name for saved model file"
    )
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("M5 Model Training Pipeline")
    print("=" * 50)
    
    # Initialize trainer
    trainer = ModelTrainer()
    
    # Load data
    print("\nLoading processed data...")
    train_df, valid_df, test_df = trainer.load_data()
    
    # Train model
    print("\nTraining model...")
    trainer.train(
        train_df,
        valid_df,
        num_boost_round=args.num_rounds,
        early_stopping_rounds=args.early_stopping,
        use_mlflow=not args.no_mlflow
    )
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_metrics = trainer.evaluate(test_df)
    print(f"Test Metrics: {test_metrics}")
    
    # Save model
    print("\nSaving model...")
    trainer.save_model(args.model_name)
    
    # Print feature importance
    print("\nTop 20 Feature Importance:")
    importance = trainer.get_feature_importance(top_n=20)
    print(importance.to_string(index=False))
    
    print("\n" + "=" * 50)
    print("Training complete!")
    print("=" * 50)


if __name__ == "__main__":
    main()
