from tools.deterministic_error_analysis import perform_error_analysis

class ErrorAnalysisAgent:
    def analyze_errors(self, df_raw, test_indices, y_test, y_pred, y_prob, threshold):
        """
        Analyze model errors and return a structured diagnostic report.
        """
        analysis = perform_error_analysis(df_raw, test_indices, y_test, y_pred, y_prob, threshold)
        
        # Build report text
        report = []
        report.append("--- Error Analysis ---")
        counts = analysis["counts"]
        report.append(f"False Negatives (Missed Churn): {counts['fn']}")
        report.append(f"True Positives (Captured Churn): {counts['tp']}")
        report.append(f"False Positives (False Alarms): {counts['fp']}")
        
        if counts['fn'] > 0:
            segments = analysis["fn_segments"]
            if 'age_group' in segments:
                report.append("\nMissed Churner Segments:")
                report.append(f"- Age Groups: {segments['age_group']}")
                report.append(f"- Country: {segments['country']}")
                report.append(f"- Active Member Status: {segments['active_member']}")
                report.append(f"- Balance Zero Status: {segments['balance_zero']}")
                report.append(f"- Products Number: {segments['products_number']}")
                report.append(f"- Average Tenure: {segments.get('tenure_avg', 0):.2f}")
            elif 'cs_group' in segments:
                report.append("\nMissed Borrower Segments:")
                report.append(f"- Credit Score Groups: {segments['cs_group']}")
                report.append(f"- Debt-to-Income Groups: {segments['dti_group']}")
                report.append(f"- Interest Rate Groups: {segments['ir_group']}")
                report.append(f"- Income Groups: {segments['inc_group']}")
                report.append(f"- Employment Length Groups: {segments['emp_group']}")
            
            prox = analysis.get("proximity", {})
            report.append("\nProbability Insights:")
            report.append(f"- Missed churners near threshold: {prox.get('near_threshold_count', 0)}")
            report.append(f"- Missed churners far below threshold: {prox.get('far_below_count', 0)}")
            report.append(f"- Average probability of missed cases: {prox.get('avg_fn_prob', 0):.4f}")
            
            if analysis.get("insights"):
                report.append("\nDeterministic Insights:")
                for insight in analysis["insights"]:
                    report.append(f"- {insight}")
        
        return analysis, "\n".join(report)
