import os
import pandas as pd
from dotenv import load_dotenv
from tools.dataset_adapter import load_dataset_config, adapt_dataset
from tools.data_loader import load_csv
from pipelines.mode4_pipeline import Mode4Pipeline

def main():
    # Load Environment
    load_dotenv()
    
    print("==================================================")
    # 1. Load Loan Dataset Config
    config_path = "config/datasets/loan_config.json"
    print(f"Loading Dataset Config: {config_path}")
    config = load_dataset_config(config_path)
    
    # 2. Load Raw Data
    df_raw = load_csv(config.get("dataset_path"))
    
    # 3. Adapt Profile
    profile = adapt_dataset(df_raw, config)
    profile["precision_floor"] = 0.40  # Set strict safety boundary for Loan Default
    profile["domain"] = "loan"
    
    print(f"Starting Mode 4 (Fully Open-Ended + Optuna HPO) for Loan Default...")
    print("==================================================")
    
    # 4. Initialize Pipeline
    pipeline = Mode4Pipeline(dataset_profile=profile, df_raw=df_raw)
    
    # 5. Run Cycle
    results = pipeline.run_cycle()
    
    print("\n==================================================")
    print("Mode 4 Loan Run Completed successfully!")
    print(f"Final Model: {results['model'].upper()}")
    print(f"Final Recall: {results['metrics']['recall']:.4f}")
    print(f"Final Precision: {results['metrics']['precision']:.4f} (Safety Floor: 0.40)")
    print(f"Final F1-Score: {results['metrics']['f1']:.4f}")
    print("==================================================")

if __name__ == "__main__":
    main()
