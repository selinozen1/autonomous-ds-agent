import json
from agents.base_agent import BaseAgent

class LLMResearchAgent(BaseAgent):
    """
    Analyzes historical results and suggests a strategy mutation from the safe template registry.
    Mode 2: Semi-Agentic Research Agent.
    """

    def __init__(self, model: str = "gpt-4o", dataset_profile: dict = None):
        super().__init__(
            name="LLMResearchAgent",
            role_description="You are a Research Lead. You analyze model failures and suggest controlled strategy mutations from an approved registry.",
            model=model
        )
        self.dataset_profile = dataset_profile or {}

    def suggest_strategy(self, attempt_history: list, revision_memory: list, strategy_memory: dict) -> dict:
        import os
        from tools.research_templates import FEATURE_REGISTRY, WEIGHTING_REGISTRY, THRESHOLD_STRATEGIES
        
        domain = self.dataset_profile.get("domain", "generic")
        
        # Read past CSV history for dedup and rejected memory
        csv_history = ""
        avoid_list = []
        csv_path = f"outputs/reports/mode2_results_{domain}_v2.csv"
        if not os.path.exists(csv_path):
            csv_path = f"outputs/reports/mode2_results_{domain}.csv"
        if os.path.exists(csv_path):
            with open(csv_path, "r", encoding="utf-8") as f:
                csv_history = f.read()
                
        # Filter registries by domain
        available_features = [k for k, v in FEATURE_REGISTRY.items() if v["domain"] in ["generic", domain]]
        available_weights = [k for k, v in WEIGHTING_REGISTRY.items() if v["domain"] in ["generic", domain]]
        available_thresholds = [k for k, v in THRESHOLD_STRATEGIES.items() if v["domain"] in ["generic", domain]]

        prompt = f'''
You are the Research Lead for an autonomous Data Science pipeline (Mode 2 Tournament).
Your goal is to suggest 3 DISTINCT model improvement strategies for the '{self.dataset_profile.get('domain', 'generic')}' domain.

Rules:
1. You MUST choose from the approved registries below. Do NOT suggest code.
2. Analyze the historical performance and memory to identify why previous attempts failed.
3. Suggest 3 completely different combinations (Candidate A, Candidate B, Candidate C) that target the current weakness.
   - Candidate A: Feature-heavy (focus on complex features).
   - Candidate B: Threshold-heavy (focus on threshold policies).
   - Candidate C: Cost-sensitive-heavy (focus on extreme weighting).

CRITICAL DEDUPLICATION RULES:
Before generating the proposals, read the CSV History below. 
- Do NOT rerun a proposal if the same feature_templates + weighting_policy + threshold_policy combination already exists in the history.
- The 3 candidates must be completely distinct from each other.

Approved Registries:
- Feature Templates: {available_features}
- Weighting Policies: {available_weights}
- Threshold Strategies: {available_thresholds}

CSV History of Previous Mode 2 Runs (Avoid these rejected combinations!):
{csv_history}

Dataset Profile:
- Target Metric (Recall): {self.dataset_profile.get('recall_target')}
- Precision Floor: {self.dataset_profile.get('precision_floor')}

Your output MUST be a valid JSON dictionary containing exactly ONE key 'candidates', which is a list of exactly 3 dictionaries.
Each dictionary MUST have the following keys:
- candidate_name: (string) E.g., "Candidate A: Feature-Heavy"
- hypothesis: (string) Why this change should help.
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

        response = self.query_llm(messages, temperature=0.3)
        if response is None:
            raise Exception("LLM query failed in LLMResearchAgent")

        raw_content = response.choices[0].message.content.strip()
        if raw_content.startswith("```json"):
            raw_content = raw_content[7:]
        if raw_content.startswith("```"):
            raw_content = raw_content[3:]
        if raw_content.endswith("```"):
            raw_content = raw_content[:-3]
        
        suggestion = json.loads(raw_content.strip())
        return suggestion
