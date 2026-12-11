import os
import csv
from datetime import datetime
from agents.llm_autoresearch_agent import LLMAutoResearchAgent
from tools.autoresearch_executor import AutoResearchExecutor
from tools.research_validator import ResearchValidator
from pipelines.research_tree import ExperimentNode

class AutoResearchPipeline:
    """
    AutoResearch Tree Pipeline: Performs a tree-based search 
    using local exploitation branches and diagnostic autopsies.
    """

    def __init__(self, dataset_profile: dict, df_raw):
        self.dataset_profile = dataset_profile
        self.df_raw = df_raw
        
        self.agent = LLMAutoResearchAgent(dataset_profile=dataset_profile)
        self.executor = AutoResearchExecutor(dataset_profile=dataset_profile)
        self.validator = ResearchValidator(dataset_profile=dataset_profile)
        
        os.makedirs("outputs/reports", exist_ok=True)
        self.domain = self.dataset_profile.get('domain', 'generic')
        self.csv_path = f"outputs/reports/autoresearch_results_{self.domain}.csv"
        self.report_path = f"outputs/reports/autoresearch_{self.domain}_report.txt"

        # Initialize CSV header if not exists
        if not os.path.isfile(self.csv_path):
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp", "node_id", "parent_id", "depth", "proposal_type", 
                    "hypothesis", "code_patch_snippet", "dsl_features", "recall", 
                    "precision", "is_accepted", "reason", "global_best_after"
                ])

    def run_tree_search(self, steps: int, starting_best_recall: float):
        print(f"\n==============================================")
        print(f"[INITIATING TREE-BASED AUTORESEARCH ({steps} Steps)]")
        print(f"Starting Global Best Recall: {starting_best_recall:.4f}")
        print(f"Precision Floor: {self.dataset_profile.get('precision_floor')}")
        print(f"==============================================\n")

        with open(self.report_path, "a", encoding="utf-8") as f:
            f.write(f"\n============================================================\n")
            f.write(f"[AUTORESEARCH TREE STARTED] Time: {datetime.now().isoformat()}\n")
            f.write(f"Starting Global Best Recall: {starting_best_recall:.4f}\n")
            f.write(f"============================================================\n")

        # 1. Initialize Root Node
        root = ExperimentNode(
            df_state=self.df_raw,
            recall=starting_best_recall,
            precision=0.4994,
            applied_dsl={
                "feature_templates": [],
                "weighting_policy_key": "none",
                "threshold_strategy_key": "default_0.50"
            },
            autopsy_report="No parent diagnostics. This is the baseline.",
            parent_id=None,
            depth=0
        )
        
        current_global_best = starting_best_recall
        active_nodes = [root]
        all_attempts = []

        for step in range(1, steps + 1):
            if not active_nodes:
                print("No more active nodes to expand. Tree search finished.")
                break
                
            # Pop the node with the highest recall (exploit best nodes first)
            active_nodes.sort(key=lambda n: n.recall, reverse=True)
            parent = active_nodes.pop(0)
            
            print(f"\n--- [STEP {step}/{steps}] Expanding Parent Node '{parent.node_id}' (Recall={parent.recall:.4f}, Depth={parent.depth}) ---")
            
            try:
                # 2. Get 2 Mutation Candidates branching from this parent
                proposals_dict = self.agent.suggest_strategy(parent, current_global_best)
                candidates = proposals_dict.get("candidates", [])
                
                for candidate in candidates:
                    suffix = candidate.get("candidate_id_suffix", "?")
                    candidate_id = f"{parent.node_id}_{suffix}"
                    p_type = candidate.get("proposal_type", "dsl")
                    
                    print(f"\nEvaluating Candidate: {candidate_id} ({p_type.upper()})")
                    print(f"Hypothesis: {candidate.get('hypothesis')}")
                    
                    # 3. Execute Candidate on Parent's df_state
                    result = self.executor.execute_proposal(parent.df_state, candidate)
                    
                    if not result["success"]:
                        err_msg = result.get('error', 'Unknown Execution Error')
                        print(f"  Execution failed: {err_msg}")
                        self._log_node(candidate_id, parent.node_id, parent.depth + 1, candidate, 0.0, 0.0, False, f"Execution Error: {err_msg}", current_global_best)
                        continue
                        
                    metrics = result["metrics"]
                    c_recall = metrics.get("recall", 0.0)
                    c_precision = metrics.get("precision", 0.0)
                    
                    # 4. Deterministic Validation against GLOBAL baseline
                    local_baseline = {"metrics": {"recall": parent.recall}}
                    global_baseline = {"metrics": {"recall": current_global_best}}
                    validation = self.validator.validate(metrics, local_baseline["metrics"], global_baseline["metrics"])
                    
                    is_global_acc = validation["is_accepted"]
                    reason = validation["reason"]
                    
                    print(f"  Result: Recall={c_recall:.4f}, Precision={c_precision:.4f}")
                    
                    # 5. Handle Branching State & Acceptance
                    if is_global_acc:
                        current_global_best = c_recall
                        print(f"  >>> NEW GLOBAL BEST! {current_global_best:.4f}")
                        child_node = ExperimentNode(
                            df_state=result["df_state"],
                            recall=c_recall,
                            precision=c_precision,
                            applied_dsl=candidate,
                            autopsy_report=result.get("autopsy_report", ""),
                            parent_id=parent.node_id,
                            depth=parent.depth + 1
                        )
                        parent.add_child(child_node)
                        active_nodes.append(child_node)
                        self._log_node(candidate_id, parent.node_id, parent.depth + 1, candidate, c_recall, c_precision, True, reason, current_global_best, autopsy=result.get("autopsy_report"))
                    elif c_recall > parent.recall:
                        # Minor improvement over parent -> Create Exploitation Branch!
                        print(f"  >>> EXPLOITATION BRANCH CREATED (Local improvement over parent: {c_recall:.4f} > {parent.recall:.4f})")
                        child_node = ExperimentNode(
                            df_state=result["df_state"],
                            recall=c_recall,
                            precision=c_precision,
                            applied_dsl=candidate,
                            autopsy_report=result.get("autopsy_report", ""),
                            parent_id=parent.node_id,
                            depth=parent.depth + 1
                        )
                        parent.add_child(child_node)
                        active_nodes.append(child_node)
                        self._log_node(candidate_id, parent.node_id, parent.depth + 1, candidate, c_recall, c_precision, False, f"Exploitation branch: {reason}", current_global_best, autopsy=result.get("autopsy_report"))
                    else:
                        print(f"  >>> REJECTED (No improvement over parent)")
                        self._log_node(candidate_id, parent.node_id, parent.depth + 1, candidate, c_recall, c_precision, False, f"Rejected: {reason}", current_global_best)
                        
            except Exception as e:
                print(f"Error expanding node {parent.node_id}: {e}")
                
        # Final Summary
        with open(self.report_path, "a", encoding="utf-8") as f:
            f.write(f"\n============================================================\n")
            f.write(f"[AUTORESEARCH TREE FINISHED]\n")
            f.write(f"Final Global Best Recall: {current_global_best:.4f}\n")
            f.write(f"Improvement: +{current_global_best - starting_best_recall:.4f}\n")
            f.write(f"============================================================\n")
            
        print(f"\n[TREE SEARCH COMPLETE] Final Best: {current_global_best:.4f}")

    def _log_node(self, node_id, parent_id, depth, proposal, recall, precision, is_acc, reason, global_best, autopsy=None):
        p_type = proposal.get("proposal_type", "dsl")
        code_snip = proposal.get("code_patch", "").replace("\n", " ")[:100] if p_type == "code_patch" else ""
        features = ", ".join(proposal.get("feature_templates", []))
        
        # CSV
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                datetime.now().isoformat(), node_id, parent_id, depth, p_type, 
                proposal.get("hypothesis", ""), code_snip, features, recall, 
                precision, "yes" if is_acc else "no", reason, global_best
            ])
            
        # Text Report
        with open(self.report_path, "a", encoding="utf-8") as f:
            f.write(f"\n--- Node: {node_id} (Parent: {parent_id}, Depth: {depth}) ---\n")
            f.write(f"Reflection on Parent: {proposal.get('reflection_on_parent_autopsy', 'N/A')}\n")
            f.write(f"Hypothesis: {proposal.get('hypothesis')}\n")
            if p_type == "code_patch":
                f.write(f"Code Patch: {proposal.get('code_patch')[:200]}...\n")
            else:
                f.write(f"Features: {features}\n")
            f.write(f"Metrics: Recall={recall:.4f}, Precision={precision:.4f}\n")
            f.write(f"Status: {'ACCEPTED (Global Winner)' if is_acc else 'REJECTED'}\n")
            f.write(f"Decision Detail: {reason}\n")
            if autopsy:
                f.write(f"\n--- AUTOPSY FOR {node_id} ---\n{autopsy}\n")
            f.write("="*50 + "\n")
