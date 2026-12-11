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

    config_path = "config/datasets/churn_config.json"
    config = load_dataset_config(config_path)
    dataset_path = config.get("dataset_path", "data/Bank Customer Churn Prediction.csv")

    raw_df = load_csv(dataset_path)
    dataset_profile = adapt_dataset(raw_df, config)
    domain = dataset_profile.get("domain", "churn")

    dataset_profile["precision_floor"] = 0.55

    print(f"\n=== INITIALIZING CHURN MODE 2 ===")
    
    baseline_best = {
        "strategy": "Attempt 1: Churn Baseline (model=RandomForest, threshold=0.50)",
        "metrics": {
            "recall": 0.7346,
            "precision": 0.5517,
            "f1_score": 0.6301,
            "positive_class_recall": 0.7346
        }
    }
    
    attempt_history = []
    revision_memory = []
    
    strategy_memory = {
        "churn_failure_context": "Previous attempts hit a ceiling around 0.7346. We need to explore specialized churn features like age segment interactions or balance-salary ratios.",
        "explicit_instructions": "Build new hypothesis using age_30_45_flag, balance_salary_ratio, tenure_by_age, or age_30_45_x_active_member. Explore different sample weights and threshold policies."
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
