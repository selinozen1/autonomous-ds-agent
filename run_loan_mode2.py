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

    config_path = os.getenv("DATASET_CONFIG", "config/datasets/loan_config.json")
    config = load_dataset_config(config_path)
    dataset_path = config.get("dataset_path", "data/Loan Default.csv")

    raw_df = load_csv(dataset_path)
    dataset_profile = adapt_dataset(raw_df, config)
    domain = dataset_profile.get("domain", "loan")

    # Force Mode 2 to use the adaptive precision floor calculated during Mode 1
    dataset_profile["precision_floor"] = 0.4007


    print(f"\n=== BYPASSING MODE 1 (Injecting User Baseline) ===")
    
    # 1. Hardcode the baseline provided by the user
    baseline_best = {
        "strategy": "Attempt 5: Cost-Sensitive Search (model=XGBoost Cost x2.0, threshold=0.8823)",
        "metrics": {
            "recall": 0.1624,
            "precision": 0.5007,
            "f1_score": 0.2452,
            "confusion_matrix": [[17302, 376], [1945, 377]],
            "positive_class_recall": 0.1624,
            "false_negatives": 1945
        }
    }
    
    # Empty attempt history (we just rely on the baseline)
    attempt_history = []
    revision_memory = []
    
    # 2. Provide the explicit loan-specific context to the LLM
    strategy_memory = {
        "loan_failure_context": "Previous attempts used credit score and DTI interaction features but failed to improve recall by the required +0.005 margin. The precision floor was easily met, but recall hit a ceiling at 0.1632.",
        "explicit_instructions_from_user": "The user has just added powerful new composite features: credit_risk_score, payment_pressure, employment_income_stability, credit_capacity, and risk_bucket_interactions. You MUST avoid previously rejected feature combinations and instead build a new hypothesis using these advanced composite features. Also, try a new weighting policy and a different threshold strategy to break the ceiling."
    }

    # 3. Run Mode 2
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
