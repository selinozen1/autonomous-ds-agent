import os
import sys
import json
from dotenv import load_dotenv
from pipelines.main_pipeline import MainPipeline
from mode3_experimental.research_pipeline import Mode3ResearchPipeline
from tools.dataset_adapter import load_dataset_config, adapt_dataset
from tools.data_loader import load_csv
from tools.global_best_tracker import load_global_best, save_global_best, update_if_better

load_dotenv()

def main():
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

    config_path = os.getenv("DATASET_CONFIG", "config/datasets/churn_config.json")
    config = load_dataset_config(config_path)
    dataset_path = config.get("dataset_path", "data/Bank Customer Churn Prediction.csv")

    raw_df = load_csv(dataset_path)
    dataset_profile = adapt_dataset(raw_df, config)
    domain = dataset_profile.get("domain", "generic")

    print(f"\n=== [MODE 3: EXPERIMENTAL BRANCH] Initializing Baseline (Domain: {domain}) ===")

    # Step 1: Run Mode 1 baseline (short run, just to warm up)
    pipeline = MainPipeline(
        dataset_path=dataset_path,
        max_retries=2,
        target_metric=config.get("target_metric", 0.80),
        dataset_profile=dataset_profile,
        model=model_name
    )
    session_best = pipeline.run()
    session_metrics = session_best.get("metrics", {})

    # Step 2: Resolve TRUE global best (persisted across all runs)
    stored_global = load_global_best(domain)

    if stored_global is None:
        # First time ever: use session result as global best
        print(f"[GlobalBest] No prior history for '{domain}'. Using session result as global best.")
        save_global_best(domain, session_metrics, source="mode1_initial")
        true_global_best = session_best
    else:
        stored_recall = stored_global["metrics"].get("recall", 0.0)
        session_recall = session_metrics.get("recall", 0.0)

        # Always keep the higher recall as global best
        if session_recall > stored_recall + 0.005:
            print(f"[GlobalBest] Session improved over stored ({session_recall:.4f} > {stored_recall:.4f}). Updating.")
            save_global_best(domain, session_metrics, source="mode1_new")
            true_global_best = session_best
        else:
            print(f"[GlobalBest] Using persisted global best: recall={stored_recall:.4f} (session={session_recall:.4f})")
            # Build a global_best dict compatible with Mode3 pipeline
            true_global_best = {"metrics": stored_global["metrics"]}

    print(f"\n[GlobalBest] True reference for Mode 3 validation: recall={true_global_best['metrics'].get('recall',0):.4f}, precision={true_global_best['metrics'].get('precision',0):.4f}")

    print("\n\n" + "="*50)
    print(f"=== TRIGGERING MODE 3: TOURNAMENT ({domain.upper()}) ===")
    print("="*50)

    # Step 3: Load domain-scoped memory
    attempt_history = session_best.get("attempt_log", [])
    revision_memory = []
    memory_path = f"outputs/memory/revision_memory_{domain}.json"
    if os.path.exists(memory_path):
        with open(memory_path, "r", encoding="utf-8") as f:
            revision_memory = json.load(f)

    # Step 4: Run Mode 3 Tournament with TRUE global best as reference
    mode3_pipeline = Mode3ResearchPipeline(
        dataset_profile=dataset_profile,
        global_best=true_global_best,
        df_raw=raw_df,
        model=model_name
    )

    winner = mode3_pipeline.run_tournament(
        attempt_history=attempt_history,
        revision_memory=revision_memory
    )

    # Step 5: If Mode 3 found a winner, persist it as the new global best
    if winner:
        promoted = update_if_better(domain, winner["metrics"], source="mode3_tournament")
        if promoted:
            print(f"\n[GlobalBest] Mode 3 winner promoted as new global best for '{domain}'!")
        else:
            print(f"\n[GlobalBest] Mode 3 winner did not surpass persisted global best. No update.")
    else:
        print(f"\n[GlobalBest] No tournament winner. Global best for '{domain}' unchanged.")


if __name__ == "__main__":
    main()
