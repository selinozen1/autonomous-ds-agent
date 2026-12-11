import json
import os
from agents.base_agent import BaseAgent

DOMAIN_RANKING_MEMORY = {
    "churn": """
- age_x_active_member interactions -> HIGH SUCCESS (captures inactive senior churn risk)
- balance_nonzero_x_inactive -> HIGH SUCCESS (zero balance customers behave differently)  
- products_per_tenure ratio -> MEDIUM SUCCESS (engagement proxy)
- salary_balance_ratio -> MEDIUM SUCCESS (financial stress indicator)
- country_x_one_product interactions -> MEDIUM SUCCESS (regional churn patterns)
- Full polynomial expansion on all columns -> FAILURE (memory errors, too many features)
- Fake columns (feature_1, date, V1) -> REJECTED (invalid schema)
""",
    "fraud": """
- Log transforms on skewed numeric variables (Amount) -> HIGH SUCCESS
- Targeted interactions (V1 * V2, Amount * V3) -> HIGH SUCCESS
- Ratio features (Amount / V5) -> HIGH SUCCESS
- Full Polynomial Expansion -> FAILURE (Memory/Schema errors)
- Fake column names (feature_1, date) -> REJECTED
""",
    "loan": """
- Income / LoanAmount ratios -> HIGH SUCCESS (solvency proxy)
- DTIRatio * InterestRate interactions -> HIGH SUCCESS (captures high debt + high cost risk)
- Bins on CreditScore -> HIGH SUCCESS (risk tier grouping)
- Bins on MonthsEmployed -> HIGH SUCCESS (employment stability tiers)
- LoanAmount / Income ratio -> HIGH SUCCESS
- Full Polynomial Expansion -> FAILURE (Memory/Schema errors)
- Fake columns (feature_1, date) -> REJECTED
""",
    "generic": """
- Log transforms on right-skewed variables -> HIGH SUCCESS
- Simple pairwise interactions -> MEDIUM SUCCESS
- Ratio features with zero protection -> HIGH SUCCESS
"""
}

DOMAIN_COLUMN_EXAMPLES = {
    "churn": """
Real columns: age, balance, country, active_member, products_number, tenure, 
              estimated_salary, credit_score, credit_card, gender
Example candidates:
- Candidate A (Activity risk): age_x_active_member, one_product_x_inactive, tenure_x_products
- Candidate B (Balance/Salary): balance_nonzero_x_inactive, salary_balance_ratio, products_per_tenure
- Candidate C (Country/Segment): country_x_one_product, age_segment_x_country, credit_score_bucket
""",
    "fraud": """
Real columns: Time, V1-V28, Amount
Example candidates:
- Candidate A: log_Amount, V1_x_V2 interaction
- Candidate B: V3_x_V4 interaction, Amount_div_V5 ratio
- Candidate C: log_Amount, log_V10, V11_div_V12 ratio
""",
    "loan": """
Real columns: Age, Income, LoanAmount, CreditScore, MonthsEmployed, NumCreditLines, InterestRate, LoanTerm, DTIRatio
Example candidates:
- Candidate A (Solvency Risk): Income_div_LoanAmount ratio, CreditScore bins, DTIRatio_x_InterestRate interaction
- Candidate B (Leverage & Stability): LoanAmount_div_Income ratio, MonthsEmployed bins, NumCreditLines_x_InterestRate interaction
- Candidate C (Cost of Debt): log_LoanAmount, log_Income, InterestRate_div_CreditScore ratio
""",
    "generic": ""
}


class Mode3Researcher(BaseAgent):
    """
    Mode 3: AutoResearch Agent (Disciplined + Domain-Aware Tournament Version).
    Proposes multiple candidate experiments using a constrained transform DSL.
    """

    def __init__(self, model: str = "gpt-4o", dataset_profile: dict = None):
        super().__init__(
            name="Mode3Researcher",
            role_description="You are a Disciplined Research Scientist. You propose specific, high-value ML experiments using a constrained API.",
            model=model
        )
        self.dataset_profile = dataset_profile or {}

    def propose_tournament(self, attempt_history: list, revision_memory: list, global_best: dict) -> dict:
        domain = self.dataset_profile.get("domain", "generic")
        target_col = self.dataset_profile.get("target_column", "target")
        columns = self.dataset_profile.get("numeric_cols", []) + self.dataset_profile.get("categorical_cols", [])

        ranking_context = DOMAIN_RANKING_MEMORY.get(domain, DOMAIN_RANKING_MEMORY["generic"])
        column_examples = DOMAIN_COLUMN_EXAMPLES.get(domain, "")

        prompt = f"""
You are leading a Multi-Candidate Tournament (Mode 3: AutoResearch).
Dataset: {self.dataset_profile.get('dataset_name', domain)}
Domain: {domain}
Columns: {columns}
Target Column: {target_col}
Current Global Best Recall: {global_best.get('metrics', {}).get('recall', 0.0)}
Precision Floor: {self.dataset_profile.get('precision_floor', 0.5)}

TASK: Propose 3 DISTINCT experimental candidates (A, B, C) to improve recall.
Each candidate must target a different hypothesis or feature family.

CONSTRAINED TRANSFORM DSL (Executor will implement these safely):
- "log": ["col1", "col2"]  → np.log1p(df[col])
- "interactions": [["col1", "col2"]]  → col1 * col2
- "ratios": [["numerator", "denominator"]]  → num / (den + 1e-6)
- "bins": {{"col1": 5}}  → ordinal quantile bins

STRICT RULES:
1. Complexity Budget: Max 3 new features per candidate.
2. Use ONLY real columns from: {columns}
3. DO NOT use target column '{target_col}'.
4. Each candidate must have a DIFFERENT approach (A ≠ B ≠ C).
5. weight_multiplier between 1.0 and 3.0.
6. model_strategy: xgboost, catboost, or lightgbm.

DOMAIN COLUMN GUIDE & EXAMPLES:
{column_examples}

RANKING MEMORY (what worked before in this domain):
{ranking_context}

RECENT HISTORY:
{json.dumps(attempt_history[-2:], indent=2)}

Your output MUST be a JSON object:
{{
  "candidates": [
    {{
      "id": "A",
      "hypothesis": "...",
      "transforms": {{
        "log": [],
        "interactions": [],
        "ratios": [],
        "bins": {{}}
      }},
      "weight_multiplier": 1.5,
      "model_strategy": "catboost"
    }},
    {{
      "id": "B",
      "hypothesis": "...",
      "transforms": {{
        "log": [],
        "interactions": [],
        "ratios": [],
        "bins": {{}}
      }},
      "weight_multiplier": 1.5,
      "model_strategy": "xgboost"
    }},
    {{
      "id": "C",
      "hypothesis": "...",
      "transforms": {{
        "log": [],
        "interactions": [],
        "ratios": [],
        "bins": {{}}
      }},
      "weight_multiplier": 2.0,
      "model_strategy": "lightgbm"
    }}
  ]
}}

Output ONLY the JSON.
"""
        messages = [
            {"role": "system", "content": self.role_description},
            {"role": "user", "content": prompt}
        ]

        response = self.query_llm(messages, temperature=0.5)
        if response is None:
            return {"candidates": []}
            
        raw_content = response.choices[0].message.content.strip()
        
        import re
        # Robustly extract JSON if wrapped in markdown code blocks
        json_match = re.search(r"```json\s*(.*?)\s*```", raw_content, re.DOTALL)
        if json_match:
            raw_content = json_match.group(1).strip()
        else:
            # Fallback to finding the first { and the last }
            first_brace = raw_content.find("{")
            last_brace = raw_content.rfind("}")
            if first_brace != -1 and last_brace != -1:
                raw_content = raw_content[first_brace:last_brace + 1].strip()
                
        try:
            return json.loads(raw_content)
        except Exception as e:
            print(f"[Mode3Researcher] JSON Decode Error: {e}. Raw content was: {response.choices[0].message.content}")
            return {"candidates": []}
