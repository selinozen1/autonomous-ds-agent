import json
import os
from agents.base_agent import BaseAgent
from tools.research_templates import FEATURE_REGISTRY, WEIGHTING_REGISTRY, THRESHOLD_STRATEGIES

class LLMMode3Agent(BaseAgent):
    """
    Mode 3: Advanced Tournament Agent.
    Strictly generates an A/B/C hypothesis competition against a high baseline.
    """

    def __init__(self, model: str = "gpt-4o", dataset_profile: dict = None):
        super().__init__(
            name="LLMMode3Agent",
            role_description="You are an elite AI Data Scientist running a Mode 3 Tournament to break a highly optimized baseline.",
            model=model
        )
        self.dataset_profile = dataset_profile or {}

    def suggest_strategy(self, attempt_history: list, revision_memory: list, strategy_memory: dict, mode2_best_recall: float) -> dict:
        domain = self.dataset_profile.get("domain", "generic")
        
        # Read past CSV history for dedup
        csv_history = ""
        avoid_list = []
        csv_path_m2 = f"outputs/reports/mode2_results_{domain}_v2.csv"
        csv_path_m3 = f"outputs/reports/mode3_tournament_{domain}.csv"
        
        for path in [csv_path_m2, csv_path_m3]:
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    csv_history += f.read() + "\n"
                
        # Filter registries by domain
        available_features = [k for k, v in FEATURE_REGISTRY.items() if v["domain"] in ["generic", domain]]
        available_weights = [k for k, v in WEIGHTING_REGISTRY.items() if v["domain"] in ["generic", domain]]
        available_thresholds = [k for k, v in THRESHOLD_STRATEGIES.items() if v["domain"] in ["generic", domain]]

        prompt = f'''
You are the elite AI Data Scientist running a Mode 3 Tournament for the '{domain}' domain.
We have already squeezed out major gains in Mode 1 and Mode 2. The new baseline to beat is exceptionally high: Recall {mode2_best_recall:.4f}.
We must break this ceiling while keeping Precision strictly >= {self.dataset_profile.get('precision_floor')}.

Your task is to generate EXACTLY 3 highly specialized Candidates (A, B, C) for a tournament:
1. Candidate A (Feature-heavy): Focus heavily on the new composite risk features. For example, consider utilizing: credit_risk_score, payment_pressure, income_stability_score, loan_affordability_score, debt_pressure_bucket.
2. Candidate B (Threshold-heavy): Keep a moderate but strong set of features, and focus on aggressive threshold search strategies (e.g., recall_at_precision_floor, f2_oriented_threshold_search, fine_grained_pr_threshold_search).
3. Candidate C (Cost-sensitive-heavy): Focus on drastically penalizing false negatives. Combine minority/risk weighting (e.g., credit_dti_risk_heavy, poor_credit_heavy).

CRITICAL RULES:
- You MUST select keys exactly from the Approved Registries below.
- Do NOT rerun any combination of features + weights + thresholds that already exists in the CSV History below. That will cause instant failure.
- The 3 candidates must be completely distinct from each other in their approach.

Approved Registries:
- Feature Templates: {available_features}
- Weighting Policies: {available_weights}
- Threshold Strategies: {available_thresholds}

CSV History of Previous Runs (Avoid these combinations!):
{csv_history}

Dataset Profile:
- Target Metric (Recall): {self.dataset_profile.get('recall_target')}
- Mode 2 Best Baseline: {mode2_best_recall:.4f}
- Precision Floor: {self.dataset_profile.get('precision_floor')}

Your output MUST be a valid JSON dictionary containing exactly ONE key 'candidates', which is a list of exactly 3 dictionaries.
Each dictionary MUST have the following keys:
- candidate_name: (string) E.g., "Candidate A: Feature-Heavy"
- hypothesis: (string) Why this specialized approach will beat {mode2_best_recall}.
- feature_templates: (list of strings) Selected keys from Feature Templates.
- weighting_policy_key: (string) Selected key from Weighting Policies.
- threshold_strategy_key: (string) Selected key from Threshold Strategies.
- reasoning: (string) Detailed justification.

Output ONLY the JSON.
'''
        messages = [
            {"role": "system", "content": f"You are {self.name}. {self.role_description}"},
            {"role": "user", "content": prompt}
        ]

        response = self.query_llm(messages, temperature=0.4) # slight bump in temp for creativity in M3
        if response is None:
            raise Exception("LLM query failed in LLMMode3Agent")

        raw_content = response.choices[0].message.content.strip()
        if raw_content.startswith("```json"):
            raw_content = raw_content[7:]
        if raw_content.startswith("```"):
            raw_content = raw_content[3:]
        if raw_content.endswith("```"):
            raw_content = raw_content[:-3]
        
        return json.loads(raw_content.strip())
