import pandas as pd
from tools.research_templates import FEATURE_REGISTRY, WEIGHTING_REGISTRY, THRESHOLD_STRATEGIES
from agents.model_agent import ModelAgent
from agents.evaluation_agent import EvaluationAgent
from agents.preprocessing_agent import PreprocessingAgent

class ResearchExecutor:
    """
    Executes a research proposal by mapping template keys to deterministic code.
    Mode 2: Semi-Agentic Research Executor.
    """

    def __init__(self, dataset_profile: dict):
        self.dataset_profile = dataset_profile
        self.model_agent = ModelAgent()
        self.evaluation_agent = EvaluationAgent()
        self.preprocessing_agent = PreprocessingAgent()

    def execute_proposal(self, df_raw: pd.DataFrame, proposal: dict) -> dict:
        print(f"\n--- [MODE 2: RESEARCH EXECUTION] ---")
        print(f"Hypothesis: {proposal.get('hypothesis')}")
        
        # 1. Apply Feature Templates
        df_research = df_raw.copy()
        applied_features = []
        for feat_key in proposal.get("feature_templates", []):
            if feat_key in FEATURE_REGISTRY:
                df_research = FEATURE_REGISTRY[feat_key]["func"](df_research)
                applied_features.append(feat_key)
        
        print(f"Applied Features: {applied_features}")

        # 2. Preprocess the mutated DF
        try:
            df_preprocessed, _ = self.preprocessing_agent.preprocess(
                df_research, dataset_profile=self.dataset_profile
            )
        except Exception as e:
            return {"success": False, "error": f"Preprocessing failed: {str(e)}"}

        # 3. Map Weighting Policy
        weight_key = proposal.get("weighting_policy_key", "none")
        weight_data = WEIGHTING_REGISTRY.get(weight_key, WEIGHTING_REGISTRY["none"])
        weight_config = weight_data.get("config")
        
        # 4. Train Model
        try:
            retrained_state = self.model_agent.train_model(
                df_preprocessed,
                strategy="research_attempt",
                feedback=f"MODE 2 RESEARCH: {proposal.get('reasoning')}",
                df_raw=df_raw
            )
            
            # 4. Evaluate
            metrics, meta = self.evaluation_agent.evaluate_model(
                retrained_state["y_test"],
                retrained_state["y_pred"]
            )
            
            return {
                "success": True,
                "metrics": metrics,
                "applied_features": applied_features,
                "retrained_state": retrained_state
            }
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
