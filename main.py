import os
import sys
from dotenv import load_dotenv
from pipelines.main_pipeline import MainPipeline
from tools.dataset_adapter import load_dataset_config, adapt_dataset
from tools.data_loader import load_csv

load_dotenv()  # Load environment variables from .env


def main():
    # Ensure OPENAI_API_KEY is set in environment or .env
    openai_key = os.getenv("OPENAI_API_KEY")
    google_key = os.getenv("GOOGLE_API_KEY")
    
    # Priority: 1. LLM_MODEL env var, 2. OpenAI key, 3. Google key failover
    model_name = os.getenv("LLM_MODEL")
    if not model_name:
        model_name = "gpt-4o" if openai_key else "gemini-flash-latest"
    
    if "gemini" in model_name.lower() and not google_key:
        print("Error: Gemini model selected but GOOGLE_API_KEY is missing.")
        sys.exit(1)
        
    print(f"Using LLM Model: {model_name}")

    # --- Config-driven entry point ---
    # Set DATASET_CONFIG env var to override. E.g.:
    #   set DATASET_CONFIG=config/datasets/creditcard_config.json
    # Default falls back to churn.
    config_path = os.getenv("DATASET_CONFIG", "config/datasets/churn_config.json")

    if not os.path.exists(config_path):
        print(f"Error: Config file '{config_path}' not found.")
        return

    config = load_dataset_config(config_path)
    dataset_path = config.get("dataset_path", "data/Bank Customer Churn Prediction.csv")

    if not os.path.exists(dataset_path):
        print(f"Error: Dataset '{dataset_path}' not found.")
        return

    # Load raw data to build dataset profile
    raw_df = load_csv(dataset_path)
    dataset_profile = adapt_dataset(raw_df, config)

    max_retries = dataset_profile.get("max_retries", 7)
    target_metric = dataset_profile.get("target_metric", 0.80)

    print(f"\n=== Autonomous DS Agent ===")
    print(f"Config: {config_path}")
    print(f"Dataset: {dataset_path}")
    print(f"Domain: {dataset_profile['domain']} | Target column: {dataset_profile['target_column']}")
    print(f"Max retries: {max_retries} | Target metric: {target_metric}")

    pipeline = MainPipeline(
        dataset_path=dataset_path,
        max_retries=max_retries,
        target_metric=target_metric,
        dataset_profile=dataset_profile,
        model=model_name
    )
    pipeline.run()


if __name__ == "__main__":
    main()
