from agents.base_agent import BaseAgent


class CriticAgent(BaseAgent):
    """
    Evaluates model performance and suggests improvements.
    Domain-agnostic: uses 'positive_class_recall' internally.
    Falls back to 'churn_recall' for backward compatibility.
    """

    def __init__(self, model: str = "gpt-4o", dataset_profile: dict = None):
        super().__init__(
            name="CriticAgent",
            role_description="You are a Critic. You evaluate metrics and suggest improvements.",
            model=model
        )
        self.dataset_profile = dataset_profile or {}

    def review(self, context_data: dict, target_metric: float) -> tuple[bool, str]:
        domain = self.dataset_profile.get("domain", "generic")
        config_precision_floor = self.dataset_profile.get("precision_floor", 0.55)
        recall_target = self.dataset_profile.get("recall_target", target_metric)
        target_column = self.dataset_profile.get("target_column", "label")

        # Use the active (adaptive) floor computed by the validator when available.
        # This keeps the critic's language consistent with the actual decision policy.
        active_floor = context_data.get("active_precision_floor", config_precision_floor)
        precision_floor = active_floor

        if context_data.get('execution_error'):
            error_msg = context_data.get('error_msg', 'Unknown Error')
            prompt = f"""
A Python execution error occurred during the pipeline.

Error Details:
{error_msg}

You are a data science critic. Please diagnose this execution error.
Your output MUST be exactly in the following format:

Model Status: FAILED

Reason:
[1-2 sentences explaining what the Python error means in the context of data science]

Business Impact:
Cannot deploy a broken pipeline, leading to operational delays.

Action:
[Provide specific bullet points on how to fix the code.]
"""
        else:
            metrics = context_data.get('metrics', {})
            # Use positive_class_recall with churn_recall as fallback
            recall_val = metrics.get('positive_class_recall') or metrics.get('churn_recall', 'Not computed')

            if domain == "churn":
                business_context = "We are doing churn prediction."
                minority_label = "churn"
            elif domain == "fraud":
                business_context = "We are doing credit card fraud detection."
                minority_label = "fraud"
            else:
                business_context = f"We are doing binary classification for target column '{target_column}'."
                minority_label = "positive class"

            floor_note = (
                f"Active precision floor this round: {active_floor:.4f} "
                f"(adaptive: max({self.dataset_profile.get('min_precision_floor', config_precision_floor):.2f}, "
                f"global_best_precision × {self.dataset_profile.get('precision_tolerance_ratio', 1.0):.2f}))."
                if active_floor != config_precision_floor
                else f"Precision floor: {precision_floor:.4f} (fixed config value)."
            )

            prompt = f"""
Analyze the following model performance:
- Domain: {domain}
- Metrics: {metrics}
- Minority Class ({minority_label}) Recall: {recall_val}

You are a data science critic. You MUST evaluate this model based on the following business rules.

Business Context:
- {business_context}
- Our realistic targets: Recall > {recall_target} and Precision >= {precision_floor:.4f}.
- {floor_note}

Decision Rules:
1. Prioritize recall for the minority ({minority_label}) class. Our goal is recall > {recall_target}.
2. Maintain acceptable precision. Our goal is precision >= {precision_floor:.4f} (active adaptive floor, NOT a fixed 0.50).
3. If BOTH recall > {recall_target} AND precision >= {precision_floor:.4f} are satisfied, you MUST APPROVE the model.
4. Otherwise, reject as NEEDS IMPROVEMENT.

Your output MUST be exactly in the following format:

Model Status: [APPROVED or NEEDS IMPROVEMENT]

Reason:
[1-2 sentences explaining the decision]

Business Impact:
[1 sentence]

Action:
[Bullet points for next steps]
"""

        messages = [
            {"role": "system", "content": f"You are {self.name}, an AI assistant specialized in data science. {self.role_description}"},
            {"role": "user", "content": prompt}
        ]

        try:
            response = self.query_llm(messages, temperature=0.2)
        except Exception as e:
            print(f"[CriticAgent] LLM query failed due to quota/connection exception: {e}. Using deterministic fallback critic explanation...")
            response = None

        metrics = context_data.get('metrics', {})
        positive_recall = metrics.get('positive_class_recall') or metrics.get('churn_recall', 0.0) or 0.0
        precision = metrics.get('precision', 0.0) or 0.0
        code_decision = (positive_recall > recall_target and precision >= precision_floor)

        if response is None:
            status_str = "APPROVED" if code_decision else "NEEDS IMPROVEMENT"
            explanation = f"""Model Status: {status_str}

Reason:
The model achieved a positive class recall of {positive_recall:.4f} and precision of {precision:.4f}. It was evaluated against a recall target of {recall_target:.2f} and an adaptive precision floor of {precision_floor:.4f}.

Business Impact:
{"The model met all criteria and is approved for production deployment." if code_decision else "Low recall on loan defaults exposes the organization to significant credit risk."}

Action:
- Tune classification threshold grids.
- Add advanced category-continuous interaction features.
- Explore cost-sensitive penalization grids (x3.0, x4.0)."""
            return code_decision, explanation

        explanation = response.choices[0].message.content.strip()

        llm_says_approved = "Model Status: APPROVED" in explanation

        if code_decision != llm_says_approved:
            mismatch_note = (
                f"\n[DECISION AUDIT] Code decision: {'APPROVED' if code_decision else 'NEEDS IMPROVEMENT'} "
                f"| LLM decision: {'APPROVED' if llm_says_approved else 'NEEDS IMPROVEMENT'} "
                f"| Recall={positive_recall:.4f}, Precision={precision:.4f} "
                f"| Final: Code decision takes precedence."
            )
            explanation += mismatch_note

        return code_decision, explanation
