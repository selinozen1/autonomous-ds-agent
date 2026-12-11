import os
import json
import datetime
from mode3_experimental.llm_researcher import Mode3Researcher
from mode3_experimental.sandbox_executor import SandboxExecutor
from tools.research_validator import ResearchValidator

class Mode3ResearchPipeline:
    """
    Mode 3: AutoResearch Pipeline (Tournament Edition).
    """

    def __init__(self, dataset_profile: dict, global_best: dict, df_raw, model: str = "gpt-4o"):
        self.dataset_profile = dataset_profile
        self.global_best = global_best
        self.df_raw = df_raw
        
        self.researcher = Mode3Researcher(model=model, dataset_profile=dataset_profile)
        self.executor = SandboxExecutor(dataset_profile=dataset_profile)
        self.validator = ResearchValidator(dataset_profile=dataset_profile)
        
        self.domain = dataset_profile.get("domain", "generic")
        os.makedirs("outputs/research_logs/mode3", exist_ok=True)

    def run_tournament(self, attempt_history: list, revision_memory: list):
        print(f"\n=== STARTING MODE 3: MULTI-CANDIDATE TOURNAMENT ({self.domain}) ===")
        
        # 1. Propose Candidates
        proposal_data = self.researcher.propose_tournament(attempt_history, revision_memory, self.global_best)
        candidates = proposal_data.get("candidates", [])
        print(f"Proposed {len(candidates)} candidates for the tournament.")
        
        tournament_results = []
        best_candidate = None
        best_improvement = -1.0

        # 2. Run Tournament
        for candidate in candidates:
            result = self.executor.run_experiment(self.df_raw, candidate)
            
            if result["success"]:
                # Validate against Global Best
                validation = self.validator.validate(result["metrics"], self.global_best["metrics"], self.global_best["metrics"])
                improvement = validation["metrics"]["global_improvement"]
                
                outcome = {
                    "id": candidate.get("id"),
                    "hypothesis": candidate.get("hypothesis"),
                    "metrics": result["metrics"],
                    "is_accepted": validation["is_accepted"],
                    "improvement": improvement,
                    "reason": validation["reason"],
                    "applied_features": result["applied_features"]
                }
                tournament_results.append(outcome)
                
                if validation["is_accepted"] and improvement > best_improvement:
                    best_improvement = improvement
                    best_candidate = outcome
            else:
                print(f"Candidate {candidate.get('id')} failed: {result.get('error')}")
                tournament_results.append({
                    "id": candidate.get("id"),
                    "success": False,
                    "error": result.get("error")
                })

        # 3. Log Tournament
        self._log_tournament(tournament_results)
        self._log_tournament_csv(tournament_results)

        # 4. Promote Best Winner
        if best_candidate:
            print(f"\n--- TOURNAMENT WINNER: Candidate {best_candidate['id']} ---")
            self._promote_to_report(best_candidate)
            return best_candidate
        
        print("\nNo candidate won the tournament.")
        return None

    def _log_tournament(self, results):
        log_entry = {
            "timestamp": datetime.datetime.now().isoformat(),
            "domain": self.domain,
            "tournament_results": results
        }
        log_path = f"outputs/research_logs/mode3/tournament_{self.domain}.json"
        log_data = []
        if os.path.exists(log_path):
            with open(log_path, "r", encoding="utf-8") as f:
                log_data = json.load(f)
        log_data.append(log_entry)
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(log_data, f, indent=2)

    def _promote_to_report(self, winner):
        report_path = self.dataset_profile.get("report_path", f"outputs/reports/{self.domain}_report.txt")
        with open(report_path, "a", encoding="utf-8") as f:
            f.write("\n\n" + "#"*50 + "\n")
            f.write(f"=== MODE 3 TOURNAMENT WINNER: Candidate {winner['id']} ===\n")
            f.write("#"*50 + "\n")
            f.write(f"Hypothesis: {winner['hypothesis']}\n")
            f.write(f"Applied Transforms: {winner['applied_features']}\n")
            f.write(f"New Recall: {winner['metrics']['recall']:.4f} (Global Improvement: {winner['improvement']:.4f})\n")
            f.write(f"Validation: {winner['reason']}\n")
            f.write("#"*50 + "\n")

    def _log_tournament_csv(self, results):
        import pandas as pd
        os.makedirs("outputs/reports", exist_ok=True)
        csv_path = f"outputs/reports/mode3_results_{self.domain}.csv"
        rows = []
        timestamp = datetime.datetime.now().isoformat()
        
        for res in results:
            if not res.get("success", True):
                continue
                
            metrics = res.get("metrics", {})
            cm = metrics.get('confusion_matrix', [])
            tn = fp = fn = tp = "N/A"
            if len(cm) == 2:
                tn = cm[0][0]
                fp = cm[0][1]
                fn = cm[1][0]
                tp = cm[1][1]
                
            row = {
                "timestamp": timestamp,
                "domain": self.domain,
                "mode": "Mode 3",
                "candidate_id": res.get("id"),
                "hypothesis": res.get("hypothesis"),
                "accuracy": metrics.get("accuracy", "N/A"),
                "precision": metrics.get("precision", "N/A"),
                "recall": metrics.get("recall", "N/A"),
                "f1_score": metrics.get("f1_score", "N/A"),
                "true_negative": tn,
                "false_positive": fp,
                "false_negative": fn,
                "true_positive": tp,
                "is_accepted": "yes" if res.get("is_accepted") else "no",
                "improvement": res.get("improvement", "N/A"),
                "reason": res.get("reason", "")
            }
            rows.append(row)
            
        if rows:
            df = pd.DataFrame(rows)
            file_exists = os.path.isfile(csv_path)
            df.to_csv(csv_path, mode='a', header=not file_exists, index=False)
            print(f"CSV report exported/appended to {csv_path}")

