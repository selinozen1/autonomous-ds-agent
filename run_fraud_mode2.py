import os
import sys
import json
from dotenv import load_dotenv
from pipelines.research_pipeline import ResearchPipeline
from tools.dataset_adapter import load_dataset_config, adapt_dataset
from tools.data_loader import load_csv

load_dotenv()

def main():
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY is not set.")
        sys.exit(1)

    config_path = "config/datasets/creditcard_config.json"
    config = load_dataset_config(config_path)
    dataset_path = config.get("dataset_path", "data/creditcard.csv")

    raw_df = load_csv(dataset_path)
    dataset_profile = adapt_dataset(raw_df, config)
    domain = dataset_profile.get("domain", "fraud")

    dataset_profile["precision_floor"] = 0.50

    print(f"\n=== INITIALIZING FRAUD MODE 2 ===")
    
    baseline_best = {
        "strategy": "Attempt 2: Fraud Baseline (model=RandomForest Cost Weighted, threshold=0.50)",
        "metrics": {
            "recall": 0.8788,
            "precision": 0.6591,
            "f1_score": 0.7532,
            "positive_class_recall": 0.8788
        }
    }
    
    attempt_history = []
    revision_memory = []
    
    strategy_memory = {
        "fraud_failure_context": "Previous attempts hit a ceiling around 0.8788. We need to explore features like log transformation of Amount or temporal hours to capture fraud patterns.",
        "explicit_instructions": "Build new hypothesis using amount_log, time_hour, or custom PCA interactions. Explore dynamic threshold tuning."
    }

    research_pipeline = ResearchPipeline(
        dataset_profile=dataset_profile,
        baseline_best=baseline_best,
        df_raw=raw_df
    )
    
    print("\n\n" + "="*50)
    print(f"=== TRIGGERING MODE 2: SEMI-AGENTIC RESEARCH (Domain: {domain}) ===")
    print("="*50)
    
    research_pipeline.run_research_cycle(
        attempt_history=attempt_history,
        revision_memory=revision_memory,
        strategy_memory=strategy_memory
    )

if __name__ == "__main__":
    main()
