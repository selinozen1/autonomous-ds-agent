import json
from agents.base_agent import BaseAgent

class LLMMode4Agent(BaseAgent):
    """
    Mode 4 Agent: Unbounded Open-Ended Research.
    Generates raw Python code for feature engineering and defines Optuna HPO bounds.
    """

    def __init__(self, dataset_profile: dict):
        role_description = (
            "You are a Senior Data Science Researcher. In this mode, you are completely free to write "
            "raw Python code to engineer novel, domain-specific features and design an Optuna search space "
            "to maximize model recall while satisfying a strict Precision Floor constraint."
        )
        super().__init__(
            name="Mode4_OpenEnded_Agent",
            role_description=role_description,
            model="gpt-4o"
        )
        self.dataset_profile = dataset_profile

    def propose_strategy(self, attempt_history: list, eda_profile: dict = None, revision_memory: list = None, error_feedback: str = None) -> dict:
        """
        Asks the LLM to analyze the EDA profile and historical memory, then choose:
        - EDA interpretation & Commentary
        - Feature engineering python code
        - Model selection (random_forest, xgboost, catboost, lightgbm)
        - Class imbalance strategy (smote, class_weight, focal_loss, none)
        - Column dropping (Feature selection)
        - Optuna HPO search space
        """
        cols = self.dataset_profile.get("columns", [])
        domain = self.dataset_profile.get("domain", "generic")
        p_floor = self.dataset_profile.get("precision_floor", 0.50)
        
        system_prompt = (
            f"You are operating in Mode 4 (Fully Autonomous Open-Ended Research - Level 4 Scientist).\n"
            f"Dataset Domain: {domain}\n"
            f"Available Columns: {cols}\n"
            f"Precision Floor Constraint: {p_floor:.4f} (Must stay above this!)\n\n"
            "Your task is to review the dataset statistics (EDA Profile) AND the historical memory of past experiments (Successful & Failed features, metrics, tracebacks) to decide the next iteration.\n"
            "You must:\n"
            "1. Write a Python function `add_features(df)` that adds new engineered features.\n"
            "2. Select the ML model ('random_forest', 'xgboost', 'lightgbm', 'catboost').\n"
            "3. Choose the class imbalance strategy ('smote', 'class_weight', 'focal_loss', 'none').\n"
            "4. Choose any raw columns to drop (Feature selection).\n"
            "5. Define the Optuna hyperparameter bounds.\n\n"
            "CRITICAL REFLECTION RULES:\n"
            "- Analyze the `REVISION MEMORY` of past attempts. If a feature or model failed or violated the Precision Floor, explain why in your hypothesis and modify your approach. Do NOT repeat the same code or strategies.\n"
            "- If previous code had tracebacks, analyze the exceptions to ensure the new code compiles without errors.\n"
            "- Do NOT use the target column inside `add_features(df)`!\n"
            "- Import all required libraries (pandas, numpy, etc.) inside the function.\n\n"
            "Format your response as a valid JSON object with the following keys:\n"
            "{\n"
            "  \"eda_interpretation\": \"Your 1-2 sentence commentary on the dataset distributions, imbalance, and anomalies.\",\n"
            "  \"hypothesis\": \"Your reflection on past memory and why this new approach will succeed where others failed.\",\n"
            "  \"feature_code\": \"def add_features(df):\\n    # import libraries here\\n    # write code here\\n    return df\",\n"
            "  \"model_choice\": \"random_forest\" | \"xgboost\" | \"lightgbm\" | \"catboost\",\n"
            "  \"imbalance_strategy\": \"smote\" | \"class_weight\" | \"focal_loss\" | \"none\",\n"
            "  \"drop_columns\": [\"col_to_drop1\", \"col_to_drop2\"],\n"
            "  \"hpo_space\": {\n"
            "     \"max_depth\": [3, 7],\n"
            "     \"learning_rate\": [0.01, 0.1]\n"
            "  }\n"
            "}"
        )
        
        user_content = "Analyze the EDA profile and historical revision memory, reflect, and propose the next strategy."
        if eda_profile:
            user_content += f"\n\nEDA PROFILE:\n{json.dumps(eda_profile, indent=2)}"
        if revision_memory:
            user_content += f"\n\nREVISION MEMORY (PAST EXPERIMENTS):\n{json.dumps(revision_memory[-8:], indent=2)}"
        if attempt_history:
            user_content += f"\n\nActive Sandbox attempts in this run: {json.dumps(attempt_history[-3:], indent=2)}"
        if error_feedback:
            user_content += f"\n\nCRITICAL Sandbox Traceback error from previous compilation attempt:\n{error_feedback}"
            
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]
        
        response = self.query_llm(messages, response_format={"type": "json_object"})
        try:
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            # Fallback
            return {
                "eda_interpretation": "Fallback due to JSON parse error",
                "hypothesis": "Fallback default",
                "feature_code": "def add_features(df):\n    return df",
                "model_choice": "xgboost",
                "imbalance_strategy": "class_weight",
                "drop_columns": [],
                "hpo_space": {"max_depth": [3, 6], "learning_rate": [0.02, 0.08]}
            }
