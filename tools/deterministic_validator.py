"""
Deterministic Validator — 3-Level, Dataset-Aware Decision Policy

Decision states (in order of priority):
  hard_reject        — precision collapsed below the adaptive safety floor
  accept             — candidate improves recall meaningfully (>= recall_margin)
  accept_as_tie_breaker — nearly equal recall but strictly better F1
  reject             — no meaningful improvement

Adaptive precision floor formula:
  active_floor = max(min_precision_floor, global_best_precision * precision_tolerance_ratio)

Primary objective : maximize recall
Safety constraint : precision must not collapse
"""


class DeterministicValidator:
    """
    Dataset-aware deterministic validator for candidate model selection.

    Config keys (read from dataset_profile):
      min_precision_floor       : absolute minimum precision allowed (default 0.35)
      precision_tolerance_ratio : floor relative to global best precision (default 0.85)
      recall_margin             : minimum recall gain required for 'accept' (default 0.005)
      tie_epsilon               : recall difference within which F1 tie-break applies (default 0.003)
    """

    # Decision state constants
    HARD_REJECT = "hard_reject"
    ACCEPT = "accept"
    ACCEPT_TIE = "accept_as_tie_breaker"
    REJECT = "reject"

    def __init__(self, dataset_profile: dict):
        self.min_precision_floor = dataset_profile.get("min_precision_floor", 0.35)
        self.precision_tolerance_ratio = dataset_profile.get("precision_tolerance_ratio", 0.85)
        self.recall_margin = dataset_profile.get("recall_margin", 0.005)
        self.tie_epsilon = dataset_profile.get("tie_epsilon", 0.003)
        # Fallback hard floor from legacy config key
        self.hard_floor_legacy = dataset_profile.get("precision_floor", 0.50)

    def compute_active_floor(self, global_best_precision: float) -> float:
        """
        Compute the active precision floor for this comparison.

        If global_best_precision is unknown (0.0), fall back to min_precision_floor
        to avoid division/multiplication artifacts.
        """
        if global_best_precision > 0.0:
            relative_floor = global_best_precision * self.precision_tolerance_ratio
        else:
            relative_floor = self.min_precision_floor
        return max(self.min_precision_floor, relative_floor)

    def validate(
        self,
        candidate: dict,
        global_best: dict,
    ) -> dict:
        """
        Validate a candidate against the current global best.

        Args:
            candidate   : dict with 'recall', 'precision', 'f1_score'
            global_best : dict with 'recall', 'precision', 'f1_score'
                          (may be empty/zero if no best exists yet)

        Returns dict:
            decision         : one of HARD_REJECT, ACCEPT, ACCEPT_TIE, REJECT
            active_floor     : the precision floor used for this decision
            reason           : human-readable explanation
            loss_reason      : 'precision_collapse' | 'insufficient_recall_gain' | None
            candidate_metrics: echo of candidate values used
        """
        cand_recall    = float(candidate.get("recall", 0.0) or 0.0)
        cand_precision = float(candidate.get("precision", 0.0) or 0.0)
        cand_f1        = float(candidate.get("f1_score", 0.0) or 0.0)

        best_recall    = float(global_best.get("recall", 0.0) or 0.0)
        best_precision = float(global_best.get("precision", 0.0) or 0.0)
        best_f1        = float(global_best.get("f1_score", 0.0) or 0.0)

        active_floor = self.compute_active_floor(best_precision)

        # ── Rule 1: Hard reject if precision collapsed ──────────────────────
        if cand_precision < active_floor:
            return {
                "decision": self.HARD_REJECT,
                "active_floor": active_floor,
                "reason": (
                    f"hard_reject: Precision ({cand_precision:.4f}) is below the adaptive "
                    f"safety floor ({active_floor:.4f}). "
                    f"[min_floor={self.min_precision_floor}, "
                    f"tolerance_ratio={self.precision_tolerance_ratio}, "
                    f"global_best_precision={best_precision:.4f}]"
                ),
                "loss_reason": "precision_collapse",
                "candidate_metrics": {
                    "recall": cand_recall,
                    "precision": cand_precision,
                    "f1_score": cand_f1,
                },
            }

        recall_gain = cand_recall - best_recall

        # ── Rule 2: Accept if recall improved meaningfully ──────────────────
        if recall_gain >= self.recall_margin:
            return {
                "decision": self.ACCEPT,
                "active_floor": active_floor,
                "reason": (
                    f"accept: Recall improved from {best_recall:.4f} to {cand_recall:.4f} "
                    f"(gain={recall_gain:.4f} >= margin={self.recall_margin}). "
                    f"Precision {cand_precision:.4f} >= floor {active_floor:.4f}."
                ),
                "loss_reason": None,
                "candidate_metrics": {
                    "recall": cand_recall,
                    "precision": cand_precision,
                    "f1_score": cand_f1,
                },
            }

        # ── Rule 3: Tie-break by F1 if recalls are nearly equal ────────────
        if abs(recall_gain) <= self.tie_epsilon and cand_f1 > best_f1:
            return {
                "decision": self.ACCEPT_TIE,
                "active_floor": active_floor,
                "reason": (
                    f"accept_as_tie_breaker: Recall difference ({recall_gain:.4f}) is within "
                    f"tie_epsilon ({self.tie_epsilon}), but F1 improved from {best_f1:.4f} "
                    f"to {cand_f1:.4f}."
                ),
                "loss_reason": None,
                "candidate_metrics": {
                    "recall": cand_recall,
                    "precision": cand_precision,
                    "f1_score": cand_f1,
                },
            }

        # ── Rule 4: Reject — no meaningful gain ────────────────────────────
        return {
            "decision": self.REJECT,
            "active_floor": active_floor,
            "reason": (
                f"reject: Recall gain ({recall_gain:.4f}) is below recall_margin "
                f"({self.recall_margin}) and F1 did not improve enough for a tie-break. "
                f"Recall: {cand_recall:.4f} vs best {best_recall:.4f}."
            ),
            "loss_reason": "insufficient_recall_gain",
            "candidate_metrics": {
                "recall": cand_recall,
                "precision": cand_precision,
                "f1_score": cand_f1,
            },
        }

    def rank(self, metrics: dict, recall_target: float, active_floor: float) -> tuple[tuple, str]:
        """
        Produce a rank tuple for sorting attempts, compatible with the pipeline's best_rank logic.

        Tier 3.0 — both targets met
        Tier 2.0 — precision safe fallback
        Tier 1.0 — high recall (precision below floor, but not collapsed)
        """
        recall    = float(metrics.get("positive_class_recall") or metrics.get("recall", 0.0) or 0.0)
        precision = float(metrics.get("precision", 0.0) or 0.0)
        f1_score  = float(metrics.get("f1_score", 0.0) or 0.0)

        if recall >= recall_target and precision >= active_floor:
            return (3.0, recall, precision), "approved_candidate"
        if precision >= active_floor:
            return (2.0, recall, precision), "precision_safe_fallback"
        return (1.0, recall, f1_score), "high_recall_fallback"
