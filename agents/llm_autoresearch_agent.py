import json
import os
from agents.base_agent import BaseAgent
from tools.research_templates import FEATURE_REGISTRY, WEIGHTING_REGISTRY, THRESHOLD_STRATEGIES

class LLMAutoResearchAgent(BaseAgent):
    """
    AutoResearch Agent: Capable of multi-turn iterative learning.
    Proposes either DSL mutations or dynamic Python code patches.
    """

    def __init__(self, model: str = "gpt-4o", dataset_profile: dict = None):
        super().__init__(
            name="LLMAutoResearchAgent",
            role_description="You are an autonomous AI Principal Data Scientist leading an iterative AutoResearch loop.",
            model=model
        )
        self.dataset_profile = dataset_profile or {}

    def suggest_strategy(self, parent_node, global_best_recall: float) -> dict:
        domain = self.dataset_profile.get("domain", "generic")
        
        # Read past CSV history for dedup
        csv_history = ""
        paths_to_check = [
            f"outputs/reports/mode2_results_{domain}_v2.csv",
            f"outputs/reports/mode3_tournament_{domain}.csv",
            f"outputs/reports/autoresearch_results_{domain}.csv"
        ]
        
        for path in paths_to_check:
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    csv_history += f.read() + "\n"
                
        # Filter registries by domain
        available_features = [k for k, v in FEATURE_REGISTRY.items() if v["domain"] in ["generic", domain]]
        available_weights = [k for k, v in WEIGHTING_REGISTRY.items() if v["domain"] in ["generic", domain]]
        available_thresholds = [k for k, v in THRESHOLD_STRATEGIES.items() if v["domain"] in ["generic", domain]]

        # Parent details
        p_id = parent_node.node_id
        p_recall = parent_node.recall
        p_prec = parent_node.precision
        p_features = parent_node.applied_dsl.get("feature_templates", [])
        p_weights = parent_node.applied_dsl.get("weighting_policy_key", "none")
        p_threshold = parent_node.applied_dsl.get("threshold_strategy_key", "default_0.50")
        p_autopsy = parent_node.autopsy_report if parent_node.autopsy_report else "No autopsy report available."

        prompt = f'''
You are an autonomous AI Principal Data Scientist leading a Tree-Based AutoResearch search.
Your goal is to beat the current Global Best Recall of {global_best_recall:.4f} by at least +0.005.
Precision MUST NOT fall below {self.dataset_profile.get('precision_floor')}.

You are expanding from Parent Node '{p_id}' which achieved:
- Recall: {p_recall:.4f}
- Precision: {p_prec:.4f}
- Applied Features: {p_features}
- Applied Weighting: {p_weights}
- Applied Threshold: {p_threshold}

PARENT AUTOPSY REPORT (Diagnostic information from the trained model):
{p_autopsy}

YOUR TASK:
Propose exactly TWO distinct child mutation candidates (Candidate A and Candidate B) branching from this parent node to improve recall.
- Use the parent's autopsy report to identify failure segments (e.g. segments with low recall) or unused features, and specifically address them.
- For each candidate, you can choose "dsl" (Approved Registries) or "code_patch" (Custom Python function).
- Do NOT rerun any combination that already exists in the CSV History below.

Approved Registries:
- Feature Templates: {available_features}
- Weighting Policies: {available_weights}
- Threshold Strategies: {available_thresholds}

CSV History (Avoid these!):
{csv_history[-2000:]}

Your output MUST be a valid JSON dictionary containing exactly two candidates in a list under the key "candidates".
Each candidate MUST have the following keys:
- candidate_id_suffix: (string) "A" or "B"
- proposal_type: (string) Exactly "dsl" or "code_patch".
- reflection_on_parent_autopsy: (string) Explicit analysis of the parent's diagnostics and how this candidate fixes them.
- hypothesis: (string) Why this mutation will improve recall.
- feature_templates: (list of strings) Selected keys from Feature Templates.
- weighting_policy_key: (string) Selected key from Weighting Policies.
- threshold_strategy_key: (string) Selected key from Threshold Strategies.
- code_patch: (string) The python code snippet. Leave as empty string "" if proposal_type is "dsl".
- reasoning: (string) Detailed justification.

Output ONLY the JSON. No markdown wrappers.
'''
        messages = [
            {"role": "system", "content": f"You are {self.name}. {self.role_description}"},
            {"role": "user", "content": prompt}
        ]

        response = self.query_llm(messages, temperature=0.5)
        if response is None:
            raise Exception("LLM query failed in LLMAutoResearchAgent")

        raw_content = response.choices[0].message.content.strip()
        if raw_content.startswith("```json"):
            raw_content = raw_content[7:]
        if raw_content.startswith("```"):
            raw_content = raw_content[3:]
        if raw_content.endswith("```"):
            raw_content = raw_content[:-3]
        
        return json.loads(raw_content.strip())
