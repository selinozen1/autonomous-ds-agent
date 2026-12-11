import os
import sys
import pandas as pd
from dotenv import load_dotenv
from pipelines.autoresearch_pipeline import AutoResearchPipeline
from tools.dataset_adapter import load_dataset_config, adapt_dataset
from tools.data_loader import load_csv

load_dotenv()

def main():
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY is not set.")
        sys.exit(1)

    print("Loading Churn dataset for AutoResearch Loop...")
    config_path = "config/datasets/churn_config.json"
    config = load_dataset_config(config_path)
    dataset_path = config.get("dataset_path", "data/Bank Customer Churn Prediction.csv")
    
    try:
        raw_df = load_csv(dataset_path)
        profile = adapt_dataset(raw_df, config)
        profile["precision_floor"] = 0.55
        df = raw_df
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    # Baseline State from outputs/memory/global_best/churn.json
    mode2_best_recall = 0.7346
    
    print(f"\n--- AUTORESEARCH CHURN INITIALIZED ---")
    
    pipeline = AutoResearchPipeline(
        dataset_profile=profile,
        df_raw=df
    )
    
    # Run tree search for N steps
    pipeline.run_tree_search(steps=3, starting_best_recall=mode2_best_recall)

if __name__ == "__main__":
    main()
