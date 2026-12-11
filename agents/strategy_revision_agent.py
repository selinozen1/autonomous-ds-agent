class StrategyRevisionAgent:
    def revise_strategy(self, metrics, attempt_history, error_analysis):
        """
        Recommend the next strategic move based on mathematical error signals.
        Domain-agnostic: uses positive_class_recall with churn_recall as fallback.
        """
        fn_count = error_analysis["counts"]["fn"]
        prox = error_analysis.get("proximity", {})
        segments = error_analysis.get("fn_segments", {})

        near_threshold = prox.get("near_threshold_count", 0)
        far_below = prox.get("far_below_count", 0)

        recommendations = []

        # 1. Threshold vs Feature Engineering
        if fn_count > 0:
            if near_threshold > far_below:
                recommendations.append("STRATEGY: REFINED THRESHOLD SEARCH. Many missed positive cases are just below the threshold. A more granular search between 0.30 and 0.45 is recommended.")
            else:
                recommendations.append("STRATEGY: FEATURE REVISION. Missed positive cases have very low probabilities, meaning the model is 'blind' to them. Recommend adding interaction features or checking for data drift.")

        # 2. Segment-specific weights
        if segments:
            # Churn domain: age_group
            age_groups = segments.get("age_group", {})
            if age_groups:
                max_age_group = max(age_groups, key=age_groups.get)
                if age_groups[max_age_group] > (fn_count * 0.5):
                    recommendations.append(f"STRATEGY: SEGMENT-WEIGHTED MODELING. Missed cases are concentrated in the {max_age_group} segment. Suggest using sample_weights to penalize errors in this segment.")
            
            # Loan domain: cs_group or dti_group
            cs_groups = segments.get("cs_group", {})
            if cs_groups:
                max_cs_group = max(cs_groups, key=cs_groups.get)
                if cs_groups[max_cs_group] > (fn_count * 0.5):
                    recommendations.append(f"STRATEGY: CREDIT-SEGMENT MODELING. Missed defaults are concentrated in the {max_cs_group} segment. Suggest focusing features or weights on this risk tier.")
                    
            dti_groups = segments.get("dti_group", {})
            if dti_groups:
                max_dti_group = max(dti_groups, key=dti_groups.get)
                if dti_groups[max_dti_group] > (fn_count * 0.5):
                    recommendations.append(f"STRATEGY: DTI-SEGMENT MODELING. Missed defaults are concentrated in the {max_dti_group} Debt-to-Income tier.")

        # 3. Model complexity
        # Use positive_class_recall generically, fall back to churn_recall
        recall = metrics.get('positive_class_recall') or metrics.get('churn_recall', 0)
        if recall < 0.60:
            recommendations.append("STRATEGY: MODEL COMPLEXITY INCREASE. Recall is significantly low. Recommend moving to a deeper ensemble search (XGBoost/CatBoost) with expanded hyperparameter space.")

        if not recommendations:
            recommendations.append("STRATEGY: STABILIZATION. Current metrics are close to target. Recommend cross-validation check to ensure stability.")

        report = []
        report.append("--- Strategy Revision Recommendation ---")
        for rec in recommendations:
            report.append(f"- {rec}")

        return "\n".join(report)
