import pandas as pd
import traceback
from tools.research_executor import ResearchExecutor

class AutoResearchExecutor(ResearchExecutor):
    """
    Extends ResearchExecutor to support dynamic Python code patching 
    for feature engineering during the AutoResearch Loop.
    """

    def apply_code_patch(self, df: pd.DataFrame, code_string: str) -> pd.DataFrame:
        """
        Safely executes a dynamically generated Python code patch.
        Expects the code to define a function that takes a DataFrame and returns a DataFrame.
        """
        local_scope = {}
        global_scope = {"pd": pd} # Provide pandas in the scope
        
        try:
            # Execute the string to define the function in local_scope
            exec(code_string, global_scope, local_scope)
            
            # Find the first callable (the function defined by the LLM)
            func = None
            for key, val in local_scope.items():
                if callable(val):
                    func = val
                    break
            
            if not func:
                raise ValueError("Code patch did not define any callable function.")
                
            # Apply the function
            df_modified = func(df.copy())
            
            # Basic validation
            if not isinstance(df_modified, pd.DataFrame):
                raise TypeError("The code patch function must return a pandas DataFrame.")
            if len(df_modified) != len(df):
                raise ValueError("The code patch altered the number of rows (Data Leakage / Invalid Operation).")
                
            return df_modified
            
        except Exception as e:
            error_msg = f"Code Patch Execution Failed: {str(e)}\n{traceback.format_exc()}"
            raise Exception(error_msg)

    def generate_autopsy(self, result: dict) -> str:
        """
        Analyzes model results to find feature importances and segment-level failures.
        """
        retrained_state = result.get("retrained_state", {})
        if not retrained_state:
            return "No model state available for autopsy."
            
        model = retrained_state.get("trained_model")
        X_test = retrained_state.get("X_test")
        y_test = retrained_state.get("y_test")
        y_pred = retrained_state.get("y_pred")
        
        if model is None or X_test is None or y_test is None or y_pred is None:
            return "Missing autopsy data."
            
        report = []
        
        # 1. Feature Importances
        try:
            importances = None
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
            elif hasattr(model, 'get_feature_importance'): # CatBoost fallback
                importances = model.get_feature_importance()
                
            if importances is not None and len(importances) == len(X_test.columns):
                feat_imp = sorted(zip(X_test.columns, importances), key=lambda x: x[1], reverse=True)
                report.append("### Feature Importances (Top 5):")
                for name, imp in feat_imp[:5]:
                    report.append(f"- {name}: {imp:.4f}")
                report.append("\n### Feature Importances (Bottom 3):")
                for name, imp in feat_imp[-3:]:
                    report.append(f"- {name}: {imp:.4f}")
        except Exception as e:
            report.append(f"Could not compute feature importances: {str(e)}")
            
        # 2. Segment-level Failure Analysis
        try:
            from sklearn.metrics import recall_score, precision_score
            report.append("\n### Segment-Level Recall:")
            
            # Map key columns dynamically (case-insensitive)
            cols = X_test.columns
            age_col = next((c for c in cols if "age" in c.lower()), None)
            dti_col = next((c for c in cols if "dti" in c.lower()), None)
            income_col = next((c for c in cols if "income" in c.lower() or "salary" in c.lower()), None)
            employ_col = next((c for c in cols if "employ" in c.lower()), None)
            credit_col = next((c for c in cols if "credit" in c.lower()), None)
            balance_col = next((c for c in cols if "balance" in c.lower()), None)
            tenure_col = next((c for c in cols if "tenure" in c.lower()), None)
            amount_col = next((c for c in cols if "amount" in c.lower()), None)
            
            segments = {}
            if age_col:
                # Older Segment
                segments["Older Segment (Age > Median)"] = X_test[age_col] > X_test[age_col].median()
            if dti_col:
                # High DTI Segment
                segments["High DTI (DTI > Median)"] = X_test[dti_col] > X_test[dti_col].median()
            if income_col:
                # Low Income Segment
                segments["Low Income/Salary (Income < Median)"] = X_test[income_col] < X_test[income_col].median()
            if employ_col:
                # Short Employment Segment
                segments["Short Employment (Employment < Median)"] = X_test[employ_col] < X_test[employ_col].median()
            if credit_col:
                # Low Credit Score
                segments["Low Credit Score (Score < Median)"] = X_test[credit_col] < X_test[credit_col].median()
            if balance_col:
                # High Balance
                segments["High Balance (Balance > Median)"] = X_test[balance_col] > X_test[balance_col].median()
            if tenure_col:
                # Short Tenure
                segments["Short Tenure (Tenure < Median)"] = X_test[tenure_col] < X_test[tenure_col].median()
            if amount_col:
                # High Amount
                segments["High Amount (Amount > Median)"] = X_test[amount_col] > X_test[amount_col].median()
                
            for seg_name, mask in segments.items():
                y_test_seg = y_test[mask]
                y_pred_seg = y_pred[mask]
                if len(y_test_seg) > 0 and y_test_seg.sum() > 0:
                    rec = recall_score(y_test_seg, y_pred_seg, zero_division=0)
                    prec = precision_score(y_test_seg, y_pred_seg, zero_division=0)
                    report.append(f"- {seg_name}: Recall={rec:.4f}, Precision={prec:.4f}")
                    
        except Exception as e:
            report.append(f"Segment failure analysis failed: {str(e)}")
            
        return "\n".join(report)

    def execute_proposal(self, df: pd.DataFrame, proposal: dict) -> dict:
        """
        Overrides the base execution to inject dynamic code patching before modeling.
        """
        proposal_type = proposal.get("proposal_type", "dsl")
        
        try:
            # 1. Apply Dynamic Code Patch (if any)
            df_mutated = df.copy()
            if proposal_type == "code_patch" and "code_patch" in proposal:
                code_string = proposal["code_patch"]
                if code_string.strip():
                    df_mutated = self.apply_code_patch(df_mutated, code_string)
            
            # 2. Proceed with the standard DSL pipeline using the mutated dataframe
            # It will apply any additional DSL feature templates, train, and evaluate.
            result = super().execute_proposal(df_mutated, proposal)
            
            # 3. If training succeeded, run the autopsy diagnostics
            if result.get("success"):
                autopsy = self.generate_autopsy(result)
                result["autopsy_report"] = autopsy
                result["df_state"] = df_mutated # Retain mutated df to pass down the tree
                
            return result
            
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
