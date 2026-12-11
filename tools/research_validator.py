class ResearchValidator:
    """
    Validates a research attempt against the baseline and business rules.
    Mode 2: Deterministic Governance.
    """

    def __init__(self, dataset_profile: dict):
        self.precision_floor = dataset_profile.get("precision_floor", 0.55)
        self.recall_target = dataset_profile.get("recall_target", 0.80)

    def validate(self, candidate_metrics: dict, local_baseline_metrics: dict, global_best_metrics: dict) -> dict:
        curr_recall = candidate_metrics.get('positive_class_recall') or candidate_metrics.get('recall') or 0.0
        curr_precision = candidate_metrics.get('precision', 0.0)
        
        local_recall = local_baseline_metrics.get('positive_class_recall') or local_baseline_metrics.get('recall') or 0.0
        global_recall = global_best_metrics.get('positive_class_recall') or global_best_metrics.get('recall') or 0.0
        
        # Mode 2 Acceptance Rules:
        # 1. Must satisfy precision floor.
        # 2. Must improve recall by at least 0.005 over the GLOBAL best.
        
        local_improvement = curr_recall - local_recall
        global_improvement = curr_recall - global_recall
        
        is_accepted = False
        reason = ""
        
        if curr_precision < self.precision_floor:
            is_accepted = False
            reason = f"Rejected: Precision ({curr_precision:.4f}) fell below the safety floor ({self.precision_floor})."
        elif global_improvement < 0.005:
            is_accepted = False
            reason = f"Rejected: Global improvement ({global_improvement:.4f}) was insufficient. Beat global best ({global_recall:.4f}) by less than 0.005."
        else:
            is_accepted = True
            reason = f"Accepted: Research candidate improved GLOBAL best recall from {global_recall:.4f} to {curr_recall:.4f} (Local improvement: {local_improvement:.4f})."

        return {
            "is_accepted": is_accepted,
            "reason": reason,
            "metrics": {
                "recall": curr_recall,
                "precision": curr_precision,
                "local_improvement": local_improvement,
                "global_improvement": global_improvement,
                "global_best_to_beat": global_recall,
                "local_baseline": local_recall
            }
        }
