import os
import json
from agents.llm_research_agent import LLMResearchAgent
from tools.research_executor import ResearchExecutor
from tools.research_validator import ResearchValidator

class ResearchPipeline:
    """
    Mode 2: Semi-Agentic Research Pipeline.
    Orchestrates the research process: Suggestion -> Execution -> Validation.
    """

    def __init__(self, dataset_profile: dict, baseline_best: dict, df_raw):
        self.dataset_profile = dataset_profile
        self.baseline_best = baseline_best
        self.df_raw = df_raw
        
        self.research_agent = LLMResearchAgent(dataset_profile=dataset_profile)
        self.executor = ResearchExecutor(dataset_profile=dataset_profile)
        self.validator = ResearchValidator(dataset_profile=dataset_profile)
        
        os.makedirs("outputs/research_logs", exist_ok=True)

    def run_research_cycle(self, attempt_history: list, revision_memory: list, strategy_memory: dict):
        import os
        import csv
        import hashlib
        import uuid
        import json
        from datetime import datetime
        
        history_recalls = [
            e.get('recall') or e.get('churn_recall') 
            for e in attempt_history if isinstance(e.get('recall') or e.get('churn_recall'), (int, float))
        ]
        baseline_recall = self.baseline_best.get("metrics", {}).get("positive_class_recall") or self.baseline_best.get("metrics", {}).get("recall") or 0.0
        global_best_recall = max(history_recalls + [baseline_recall])
        
        print(f"Global Best Recall to beat: {global_best_recall:.4f}")

        # 1. Get Suggestion (Tournament Mode: 3 Candidates)
        proposals_wrapper = self.research_agent.suggest_strategy(
            attempt_history, revision_memory, strategy_memory
        )
        candidates = proposals_wrapper.get("candidates", [])
        if not candidates:
            # Fallback if LLM failed to wrap in 'candidates'
            candidates = [proposals_wrapper]
            
        print(f"\\n--- [MODE 2 TOURNAMENT: {len(candidates)} Candidates Generated] ---")
        
        best_tournament_candidate = None
        best_tournament_recall = -1.0
        
        csv_path = f"outputs/reports/mode2_results_{self.dataset_profile.get('domain', 'generic')}_v2.csv"
        file_exists = os.path.isfile(csv_path)
        ts_now = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_id = f"M2_{self.dataset_profile.get('domain', 'generic').upper()}_{ts_now}"
        
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    "run_id", "experiment_id", "candidate_id", "timestamp",
                    "duplicate_group", "proposal_source",
                    "hypothesis", "feature_templates", "weighting_policy", "threshold_policy",
                    "global_baseline_recall", "global_baseline_precision",
                    "baseline_recall", "baseline_precision",
                    "active_precision_floor", "precision_floor",
                    "recall", "precision", "f1_score", "false_negatives",
                    "global_recall_improvement", "local_accepted", "global_accepted", "selected_final",
                    "global_best_after", "validator_decision", "validation_reason"
                ])
        
        all_results = []
        csv_rows_to_write = []
        
        for idx, candidate in enumerate(candidates):
            candidate_name = candidate.get('candidate_name', f"Candidate {idx+1}")
            print(f"\n>> Evaluating {candidate_name}")
            
            # 2. Execute
            result = self.executor.execute_proposal(self.df_raw, candidate)
            
            if not result["success"]:
                print(f"Execution failed: {result.get('error')}")
                continue
                
            # 3. Validate
            local_baseline = {"metrics": {"recall": baseline_recall}}
            global_baseline = {"metrics": {"recall": global_best_recall}}
            validation = self.validator.validate(result["metrics"], local_baseline["metrics"], global_baseline["metrics"])
            
            # Tracking for tournament winner
            c_recall = result["metrics"].get("recall", 0.0)
            if c_recall > best_tournament_recall and validation["is_accepted"]:
                best_tournament_recall = c_recall
                best_tournament_candidate = {
                    "candidate": candidate,
                    "result": result,
                    "validation": validation,
                    "name": candidate_name
                }
                
            all_results.append((candidate, result, validation, candidate_name))
            
            # 4. Prepare CSV Row
            run_id = str(uuid.uuid4())[:8]
            features = sorted(candidate.get("feature_templates", []))
            weighting = candidate.get("weighting_policy_key", "")
            threshold = candidate.get("threshold_strategy_key", "")
            dup_str = f"{','.join(features)}|{weighting}|{threshold}"
            duplicate_group = hashlib.md5(dup_str.encode()).hexdigest()[:10]
            
            g_recall = validation["metrics"]["global_best_to_beat"]
            l_recall = validation["metrics"]["local_baseline"]
            c_precision = result["metrics"].get("precision", 0.0)
            p_floor = self.dataset_profile.get("precision_floor", 0.5)
            is_acc = validation["is_accepted"]
            
            row = [
                run_id, exp_id, f"{exp_id}_{chr(65+idx)}", datetime.now().isoformat(),
                duplicate_group, "LLM_Agent",
                candidate.get("hypothesis", ""),
                ", ".join(features), weighting, threshold,
                g_recall, self.baseline_best["metrics"].get("precision", 0.0) if self.baseline_best else "",
                l_recall, self.baseline_best["metrics"].get("precision", 0.0) if self.baseline_best else "",
                p_floor, p_floor,
                c_recall, c_precision, result["metrics"].get("f1_score", ""),
                result["metrics"].get("confusion_matrix", [[0,0],[0,0]])[1][0] if "confusion_matrix" in result["metrics"] else "",
                validation["metrics"]["global_improvement"],
                "yes" if is_acc else "no", "yes" if is_acc else "no", "no", # selected_final placeholder
                "yes" if is_acc else "no",
                "accepted" if is_acc else "rejected",
                validation["reason"]
            ]
            csv_rows_to_write.append((candidate_name, row))
            
        # 5. Write to CSV all at once, updating selected_final for the winner
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for c_name, row in csv_rows_to_write:
                if best_tournament_candidate and best_tournament_candidate["name"] == c_name:
                    row[23] = "yes"  # selected_final index
                writer.writerow(row)
                
        if not best_tournament_candidate:
            return
            
        # 5. Append WINNER to Text Report
        best_val = best_tournament_candidate["validation"]
        best_cand = best_tournament_candidate["candidate"]
        best_res = best_tournament_candidate["result"]
        
        report_path = self.dataset_profile.get("report_path", "outputs/reports/final_report.txt")
        if os.path.exists(report_path):
            with open(report_path, "a", encoding="utf-8") as f:
                f.write("\n\n" + "="*50 + "\n")
                f.write(f"=== MODE 2: TOURNAMENT WINNER ({best_tournament_candidate['name']}) (Status: {'ACCEPTED' if best_val['is_accepted'] else 'REJECTED'}) ===\n")
                f.write("="*50 + "\n")
                f.write(f"Hypothesis: {best_cand.get('hypothesis')}\n")
                f.write(f"New Features: {best_res.get('applied_features')}\n")
                f.write(f"New Recall: {best_res['metrics']['recall']:.4f}\n")
                f.write(f"New Precision: {best_res['metrics']['precision']:.4f}\n")
                f.write(f"Improvement over Global Best: {best_val['metrics']['global_improvement']:.4f}\n")
                f.write(f"Validation Note: {best_val['reason']}\n")
                f.write("="*50 + "\n")
                
        return best_tournament_candidate
