import os
import sys
import json
from dotenv import load_dotenv
from pipelines.main_pipeline import MainPipeline
from pipelines.research_pipeline import ResearchPipeline
from tools.dataset_adapter import load_dataset_config, adapt_dataset
from tools.data_loader import load_csv

load_dotenv()

def main():
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY is not set.")
        sys.exit(1)

    config_path = os.getenv("DATASET_CONFIG", "config/datasets/churn_config.json")
    config = load_dataset_config(config_path)
    dataset_path = config.get("dataset_path", "data/Bank Customer Churn Prediction.csv")

    # Load raw data
    raw_df = load_csv(dataset_path)
    dataset_profile = adapt_dataset(raw_df, config)
    domain = dataset_profile.get("domain", "generic")

    print(f"\n=== [MODE 1] Initializing Baseline Pipeline (Domain: {domain}) ===")
    pipeline = MainPipeline(
        dataset_path=dataset_path,
        max_retries=5, # Run more attempts to get a high baseline
        target_metric=config.get("target_metric", 0.80),
        dataset_profile=dataset_profile,
    )
    # Run Mode 1 to get a baseline
    baseline_best = pipeline.run()

    print("\n\n" + "="*50)
    print(f"=== TRIGGERING MODE 2: SEMI-AGENTIC RESEARCH (Domain: {domain}) ===")
    print("="*50)

    # 1. Prepare domain-scoped history and memory for LLM Research Agent
    attempt_history = baseline_best.get("attempt_log", [])
    
    revision_memory = []
    memory_path = f"outputs/memory/revision_memory_{domain}.json"
    if os.path.exists(memory_path):
        with open(memory_path, "r", encoding="utf-8") as f:
            revision_memory = json.load(f)

    strategy_memory = {}
    strat_path = f"outputs/memory/strategy_memory_{domain}.json"
    if os.path.exists(strat_path):
        with open(strat_path, "r", encoding="utf-8") as f:
            strategy_memory = json.load(f)

    # 2. Run Mode 2
    research_pipeline = ResearchPipeline(
        dataset_profile=dataset_profile,
        baseline_best=baseline_best,
        df_raw=raw_df
    )
    
    research_pipeline.run_research_cycle(
        attempt_history=attempt_history,
        revision_memory=revision_memory,
        strategy_memory=strategy_memory
    )

if __name__ == "__main__":
    main()
