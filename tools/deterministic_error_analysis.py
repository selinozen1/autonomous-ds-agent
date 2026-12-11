import pandas as pd
import numpy as np

def perform_error_analysis(df_raw, test_indices, y_test, y_pred, y_prob, threshold):
    """
    Perform a deterministic analysis of model errors, focusing on False Negatives.
    """
    # 1. Prepare evaluation dataframe
    eval_df = df_raw.iloc[test_indices].copy()
    eval_df['y_test'] = y_test.values if hasattr(y_test, 'values') else y_test
    eval_df['y_pred'] = y_pred
    eval_df['y_prob'] = y_prob
    
    # 2. Identify error segments
    tp_mask = (eval_df['y_test'] == 1) & (eval_df['y_pred'] == 1)
    fp_mask = (eval_df['y_test'] == 0) & (eval_df['y_pred'] == 1)
    fn_mask = (eval_df['y_test'] == 1) & (eval_df['y_pred'] == 0)
    
    tp_count = int(tp_mask.sum())
    fp_count = int(fp_mask.sum())
    fn_count = int(fn_mask.sum())
    
    fn_df = eval_df[fn_mask].copy()
    
    # 3. Analyze segments in False Negatives
    analysis = {
        "counts": {
            "tp": tp_count,
            "fp": fp_count,
            "fn": fn_count
        },
        "fn_segments": {}
    }
    
    if fn_count > 0:
        # Probability proximity
        near_threshold = fn_df[fn_df['y_prob'] >= (threshold - 0.15)]
        far_below = fn_df[fn_df['y_prob'] < (threshold - 0.20)]
        
        analysis["proximity"] = {
            "near_threshold_count": int(len(near_threshold)),
            "far_below_count": int(len(far_below)),
            "avg_fn_prob": float(fn_df['y_prob'].mean())
        }
        
        # Actionable insights (deterministic logic)
        insights = []
        if analysis["proximity"]["near_threshold_count"] > (fn_count * 0.4):
            insights.append("A significant portion of missed defaults are near the threshold. Minor threshold tuning might improve recall.")
        if analysis["proximity"]["far_below_count"] > (fn_count * 0.4):
            insights.append("Many missed defaults have very low predicted probability. This suggests the model lacks features to identify these cases.")

        # Detect Churn domain
        if "age" in fn_df.columns and "country" in fn_df.columns:
            # Age groups
            bins = [0, 30, 45, 60, 100]
            labels = ["<30", "30-45", "45-60", "60+"]
            fn_df['age_group'] = pd.cut(fn_df['age'], bins=bins, labels=labels)
            analysis["fn_segments"]["age_group"] = fn_df['age_group'].value_counts().to_dict()
            
            analysis["fn_segments"]["country"] = fn_df['country'].value_counts().to_dict()
            analysis["fn_segments"]["active_member"] = fn_df['active_member'].value_counts().to_dict()
            
            fn_df['balance_zero'] = (fn_df['balance'] == 0).astype(int)
            analysis["fn_segments"]["balance_zero"] = fn_df['balance_zero'].value_counts().to_dict()
            analysis["fn_segments"]["products_number"] = fn_df['products_number'].value_counts().to_dict()
            analysis["fn_segments"]["tenure_avg"] = float(fn_df['tenure'].mean())
            
            if analysis["fn_segments"]["age_group"]:
                max_age_group = max(analysis["fn_segments"]["age_group"], key=analysis["fn_segments"]["age_group"].get)
                if analysis["fn_segments"]["age_group"][max_age_group] > (fn_count * 0.5):
                    insights.append(f"Most missed churners are in the {max_age_group} age group. Consider segment-specific features for this age.")

        # Detect Loan domain
        elif "CreditScore" in fn_df.columns and "DTIRatio" in fn_df.columns:
            # Credit Score groups
            bins_cs = [0, 580, 670, 740, 850]
            labels_cs = ["Poor (<580)", "Fair (580-669)", "Good (670-739)", "Excellent (740+)"]
            fn_df['cs_group'] = pd.cut(fn_df['CreditScore'], bins=bins_cs, labels=labels_cs)
            analysis["fn_segments"]["cs_group"] = fn_df['cs_group'].value_counts().to_dict()
            
            # DTI Ratio groups
            bins_dti = [0.0, 0.3, 0.5, 1.0]
            labels_dti = ["Low (<0.3)", "Medium (0.3-0.5)", "High (>0.5)"]
            fn_df['dti_group'] = pd.cut(fn_df['DTIRatio'], bins=bins_dti, labels=labels_dti)
            analysis["fn_segments"]["dti_group"] = fn_df['dti_group'].value_counts().to_dict()

            # Interest Rate groups
            bins_ir = [0, 10, 18, 100]
            labels_ir = ["Low (<10%)", "Medium (10-18%)", "High (>18%)"]
            fn_df['ir_group'] = pd.cut(fn_df['InterestRate'], bins=bins_ir, labels=labels_ir)
            analysis["fn_segments"]["ir_group"] = fn_df['ir_group'].value_counts().to_dict()

            # Income groups
            bins_inc = [0, 40000, 80000, 10000000]
            labels_inc = ["Low (<$40k)", "Medium ($40k-$80k)", "High (>$80k)"]
            fn_df['inc_group'] = pd.cut(fn_df['Income'], bins=bins_inc, labels=labels_inc)
            analysis["fn_segments"]["inc_group"] = fn_df['inc_group'].value_counts().to_dict()

            # Months Employed groups
            bins_emp = [0, 12, 36, 1000]
            labels_emp = ["Short (<12m)", "Medium (12-36m)", "Long (>36m)"]
            fn_df['emp_group'] = pd.cut(fn_df['MonthsEmployed'], bins=bins_emp, labels=labels_emp)
            analysis["fn_segments"]["emp_group"] = fn_df['emp_group'].value_counts().to_dict()

            if analysis["fn_segments"]["cs_group"]:
                max_cs_group = max(analysis["fn_segments"]["cs_group"], key=analysis["fn_segments"]["cs_group"].get)
                if analysis["fn_segments"]["cs_group"][max_cs_group] > (fn_count * 0.5):
                    insights.append(f"Most missed defaults are in the {max_cs_group} credit score segment. Focus on risk representation here.")
                
            if analysis["fn_segments"]["dti_group"]:
                max_dti_group = max(analysis["fn_segments"]["dti_group"], key=analysis["fn_segments"]["dti_group"].get)
                if analysis["fn_segments"]["dti_group"][max_dti_group] > (fn_count * 0.5):
                    insights.append(f"Most missed defaults occur in the {max_dti_group} Debt-to-Income segment.")

        analysis["insights"] = insights

    return analysis
