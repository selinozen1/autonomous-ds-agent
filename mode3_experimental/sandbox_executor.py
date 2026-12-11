import pandas as pd
import numpy as np
import json
from agents.model_agent import ModelAgent
from agents.evaluation_agent import EvaluationAgent
from agents.preprocessing_agent import PreprocessingAgent

class SandboxExecutor:
    """
    Executes Mode 3 DSL-based proposals.
    Translates JSON transforms into deterministic code.
    """

    def __init__(self, dataset_profile: dict):
        self.dataset_profile = dataset_profile
        self.model_agent = ModelAgent()
        self.evaluation_agent = EvaluationAgent()
        self.preprocessing_agent = PreprocessingAgent()

    def run_experiment(self, df_raw: pd.DataFrame, candidate: dict) -> dict:
        print(f"\n--- [MODE 3: DSL EXECUTION - Candidate {candidate.get('id')}] ---")
        
        target_col = self.dataset_profile.get("target_column")
        df_exp = df_raw.drop(columns=[target_col]).copy()
        original_target = df_raw[target_col].copy()
        
        transforms = candidate.get("transforms", {})
        available_cols = set(df_exp.columns)
        applied_features = []

        try:
            # 1. Static Checks & Execution (DSL Translation)
            
            # LOG Transforms
            for col in transforms.get("log", []):
                if col in available_cols:
                    new_name = f"log_{col}"
                    df_exp[new_name] = np.log1p(df_exp[col])
                    applied_features.append(new_name)
                else:
                    return {"success": False, "error": f"Invalid column in 'log': {col}"}

            # INTERACTION Transforms
            for pair in transforms.get("interactions", []):
                if len(pair) == 2 and pair[0] in available_cols and pair[1] in available_cols:
                    new_name = f"{pair[0]}_x_{pair[1]}"
                    df_exp[new_name] = df_exp[pair[0]] * df_exp[pair[1]]
                    applied_features.append(new_name)
                else:
                    return {"success": False, "error": f"Invalid pair in 'interactions': {pair}"}

            # RATIO Transforms
            for pair in transforms.get("ratios", []):
                if len(pair) == 2 and pair[0] in available_cols and pair[1] in available_cols:
                    new_name = f"{pair[0]}_div_{pair[1]}"
                    df_exp[new_name] = df_exp[pair[0]] / (df_exp[pair[1]] + 1e-6)
                    applied_features.append(new_name)
                else:
                    return {"success": False, "error": f"Invalid pair in 'ratios': {pair}"}

            # BIN Transforms
            for col, n_bins in transforms.get("bins", {}).items():
                if col in available_cols:
                    new_name = f"bin_{col}_{n_bins}"
                    df_exp[new_name] = pd.qcut(df_exp[col], q=n_bins, labels=False, duplicates='drop')
                    applied_features.append(new_name)
                else:
                    return {"success": False, "error": f"Invalid column in 'bins': {col}"}

            # Re-attach target
            df_exp[target_col] = original_target
            
        except Exception as e:
            return {"success": False, "error": f"DSL Translation Error: {str(e)}"}

        # 2. Preprocess
        try:
            df_preprocessed, _ = self.preprocessing_agent.preprocess(df_exp, dataset_profile=self.dataset_profile)
        except Exception as e:
            return {"success": False, "error": f"Preprocessing error: {str(e)}"}

        # 3. Train & Evaluate
        try:
            feedback_data = {
                "multiplier": candidate.get("weight_multiplier", 1.0),
                "model_strategy": candidate.get("model_strategy", "catboost")
            }
            
            result = self.model_agent.train_model(
                df_preprocessed,
                strategy="research_attempt",
                feedback=f"MODE 3 DSL EXPERIMENT: {json.dumps(feedback_data)}",
                df_raw=df_raw
            )
            
            metrics, meta = self.evaluation_agent.evaluate_model(result["y_test"], result["y_pred"])
            
            return {
                "success": True,
                "metrics": metrics,
                "hypothesis": candidate.get("hypothesis"),
                "applied_features": applied_features
            }
        except Exception as e:
            return {"success": False, "error": f"Training error: {str(e)}"}
