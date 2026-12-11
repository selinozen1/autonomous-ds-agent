import os
import json
import csv
import hashlib
import uuid
from datetime import datetime
from agents.llm_mode3_agent import LLMMode3Agent
from tools.research_executor import ResearchExecutor
from tools.research_validator import ResearchValidator

class Mode3Pipeline:
    """
    Mode 3: Tournament Pipeline.
    A dedicated, advanced A/B/C hypothesis competition against a very strong Mode 2 baseline.
    """

    def __init__(self, dataset_profile: dict, baseline_best: dict, df_raw):
        self.dataset_profile = dataset_profile
        self.baseline_best = baseline_best
        self.df_raw = df_raw
        
        self.mode3_agent = LLMMode3Agent(dataset_profile=dataset_profile)
        self.executor = ResearchExecutor(dataset_profile=dataset_profile)
        self.validator = ResearchValidator(dataset_profile=dataset_profile)
        
        os.makedirs("outputs/research_logs", exist_ok=True)
        os.makedirs("outputs/reports", exist_ok=True)

    def run_tournament(self, attempt_history: list, revision_memory: list, strategy_memory: dict, mode2_best_recall: float):
        print(f"\n==============================================")
        print(f"[INITIATING MODE 3 TOURNAMENT (A/B/C)]")
        print(f"Target Baseline to Beat: {mode2_best_recall:.4f}")
        print(f"Minimum Accepted Recall (+0.005): {mode2_best_recall + 0.005:.4f}")
        print(f"Precision Floor: {self.dataset_profile.get('precision_floor')}")
        print(f"==============================================\n")

        # 1. Get Suggestion (Tournament Mode: 3 Candidates)
        proposals_wrapper = self.mode3_agent.suggest_strategy(
            attempt_history, revision_memory, strategy_memory, mode2_best_recall
        )
        candidates = proposals_wrapper.get("candidates", [])
        if not candidates:
            candidates = [proposals_wrapper]
            
        print(f"--- [MODE 3 TOURNAMENT: {len(candidates)} Candidates Generated] ---")
        
        best_tournament_candidate = None
        best_tournament_recall = mode2_best_recall # Must beat this
        
        csv_path = f"outputs/reports/mode3_tournament_{self.dataset_profile.get('domain', 'generic')}.csv"
        file_exists = os.path.isfile(csv_path)
        ts_now = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_id = f"M3_{self.dataset_profile.get('domain', 'generic').upper()}_{ts_now}"
        
        # Initialize CSV header if not exists
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    "timestamp", "candidate_id", "hypothesis", "applied_features", 
                    "weighting_policy", "threshold_policy", "recall", "precision", 
                    "f1", "false_negatives", "global_recall_improvement", 
                    "is_accepted", "reason", "selected_final"
                ])
        
        all_results = []
        csv_rows_to_write = []
        
        for idx, candidate in enumerate(candidates):
            candidate_name = candidate.get('candidate_name', f"Candidate {chr(65+idx)}")
            print(f"\n>> Evaluating Mode 3 Candidate: {candidate_name}")
            
            # 2. Execute
            result = self.executor.execute_proposal(self.df_raw, candidate)
            
            if not result["success"]:
                print(f"Execution failed: {result.get('error')}")
                continue
                
            # 3. Validate (using Mode 2 best as both local and global baseline for this tournament)
            local_baseline = {"metrics": {"recall": mode2_best_recall}}
            global_baseline = {"metrics": {"recall": mode2_best_recall}}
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
            features = sorted(candidate.get("feature_templates", []))
            weighting = candidate.get("weighting_policy_key", "")
            threshold = candidate.get("threshold_strategy_key", "")
            
            c_precision = result["metrics"].get("precision", 0.0)
            c_f1 = result["metrics"].get("f1_score", "")
            fn = result["metrics"].get("confusion_matrix", [[0,0],[0,0]])[1][0] if "confusion_matrix" in result["metrics"] else ""
            is_acc = validation["is_accepted"]
            
            row = [
                datetime.now().isoformat(),
                f"{exp_id}_{chr(65+idx)}",
                candidate.get("hypothesis", ""),
                ", ".join(features),
                weighting,
                threshold,
                c_recall,
                c_precision,
                c_f1,
                fn,
                validation["metrics"]["global_improvement"],
                "yes" if is_acc else "no",
                validation["reason"],
                "no" # selected_final placeholder
            ]
            csv_rows_to_write.append((candidate_name, row))
            
        # 5. Write to CSV all at once, updating selected_final for the winner
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            for c_name, row in csv_rows_to_write:
                if best_tournament_candidate and best_tournament_candidate["name"] == c_name:
                    row[-1] = "yes"  # selected_final index
                writer.writerow(row)
                
        # 6. Write to Text Report (Always summarize the tournament)
        report_path = self.dataset_profile.get("report_path", f"outputs/reports/{self.dataset_profile.get('domain')}_report.txt")
        if os.path.exists(report_path):
            with open(report_path, "a", encoding="utf-8") as f:
                f.write("\n\n" + "="*60 + "\n")
                f.write(f"[MODE 3 TOURNAMENT COMPLETED]\n")
                f.write("="*60 + "\n")
                for c_name, row in csv_rows_to_write:
                    f.write(f"- {c_name} | Recall: {row[6]:.4f} | Prec: {row[7]:.4f} | Accepted: {row[11]}\n")
                
                if best_tournament_candidate:
                    best_val = best_tournament_candidate["validation"]
                    best_cand = best_tournament_candidate["candidate"]
                    best_res = best_tournament_candidate["result"]
                    f.write(f"\n[TOURNAMENT WINNER: {best_tournament_candidate['name']}]\n")
                    f.write(f"Hypothesis: {best_cand.get('hypothesis')}\n")
                    f.write(f"Applied Features: {best_res.get('applied_features')}\n")
                    f.write(f"Recall: {best_res['metrics']['recall']:.4f}\n")
                    f.write(f"Precision: {best_res['metrics']['precision']:.4f}\n")
                    f.write(f"Improvement over Mode 2 Baseline ({mode2_best_recall:.4f}): +{best_val['metrics']['global_improvement']:.4f}\n")
                else:
                    f.write(f"\n[NO WINNER: None of the candidates beat the baseline + threshold while maintaining precision.]\n")
                f.write("="*60 + "\n")
                
        return best_tournament_candidate
