"""Monitoring Command - CLI untuk drift detection"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.services.MonitoringService import MonitoringService


def main():
    parser = argparse.ArgumentParser(description="Monitor data drift and model health")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.3,
        help="Drift threshold for retraining trigger"
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save HTML reports"
    )
    
    args = parser.parse_args()
    
    print("=" * 50)
    print("M5 Monitoring - Drift Detection")
    print("=" * 50)
    
    # Initialize monitoring service
    monitor = MonitoringService()
    
    # Check drift
    print("\nChecking data drift...")
    drift_result = monitor.check_drift(threshold=args.threshold)
    
    # Print results
    print("\n" + "-" * 40)
    print("DRIFT DETECTION RESULTS")
    print("-" * 40)
    print(f"Dataset Drift Detected: {drift_result['dataset_drift']}")
    print(f"Drift Share: {drift_result['drift_share']:.2%}")
    print(f"Threshold: {drift_result['threshold']:.2%}")
    print(f"Requires Retraining: {drift_result['requires_retraining']}")
    print(f"Recommendation: {drift_result['recommendation']}")
    
    print("\n" + "=" * 50)
    print("Monitoring complete!")
    print("=" * 50)
    
    # Exit with code 1 if retraining needed (for CI/CD)
    if drift_result['requires_retraining']:
        print("\n⚠️  Action Required: Model retraining recommended!")
        sys.exit(1)
    else:
        print("\n✅ Model is healthy, no action needed.")
        sys.exit(0)


if __name__ == "__main__":
    main()
