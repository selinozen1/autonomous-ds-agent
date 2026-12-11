import os
import sys
import pandas as pd
import json
from dotenv import load_dotenv
from pipelines.mode3_pipeline import Mode3Pipeline
from tools.dataset_adapter import load_dataset_config, adapt_dataset
from tools.data_loader import load_csv

load_dotenv()

def main():
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY is not set.")
        sys.exit(1)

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

    # Initialize Memory
    attempt_history = []
    revision_memory = []
    strategy_memory = {
        "best_features": ["feat_age_30_45", "feat_balance_salary_ratio"],
        "rejected_strategies": []
    }

    # Mode 2 Baseline
    mode2_best_recall = 0.7346
    baseline_best = {
        "metrics": {
            "recall": mode2_best_recall,
            "precision": 0.5517,
        }
    }

    print(f"\n--- MODE 3 TOURNAMENT INITIALIZED (CHURN) ---")
    print(f"Target: Beat {mode2_best_recall:.4f} Recall (Mode 2 Best) by at least 0.005.")
    
    pipeline = Mode3Pipeline(
        dataset_profile=profile,
        baseline_best=baseline_best,
        df_raw=df
    )
    
    winner = pipeline.run_tournament(
        attempt_history=attempt_history,
        revision_memory=revision_memory,
        strategy_memory=strategy_memory,
        mode2_best_recall=mode2_best_recall
    )

    if winner:
        print(f"\n[WINNER PROMOTED]")
        print(f"Candidate: {winner['name']}")
        print(f"Recall: {winner['result']['metrics']['recall']:.4f}")
    else:
        print(f"\n[NO WINNER] The baseline of {mode2_best_recall:.4f} holds strong.")

if __name__ == "__main__":
    main()
