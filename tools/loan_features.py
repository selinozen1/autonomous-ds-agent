import pandas as pd
import numpy as np

def loan_select_features(df: pd.DataFrame, target_column: str = "Default") -> tuple[pd.DataFrame, dict]:
    """
    Loan-specific feature engineering.
    Restricts the feature space to a small, high-signal, domain-specific feature set
    consisting of the base features and exactly 8 custom risk features.
    """
    df_engineered = df.copy()
    new_cols = []

    # 1. loan_to_income_ratio (LoanAmount / (Income + 1))
    if "LoanAmount" in df.columns and "Income" in df.columns:
        df_engineered["loan_to_income_ratio"] = df["LoanAmount"] / (df["Income"] + 1)
        new_cols.append("loan_to_income_ratio")

    # 2. income_to_loan_ratio (Income / (LoanAmount + 1))
    if "Income" in df.columns and "LoanAmount" in df.columns:
        df_engineered["income_to_loan_ratio"] = df["Income"] / (df["LoanAmount"] + 1)
        new_cols.append("income_to_loan_ratio")

    # 3. creditscore_x_dti (CreditScore * DTIRatio)
    if "CreditScore" in df.columns and "DTIRatio" in df.columns:
        df_engineered["creditscore_x_dti"] = df["CreditScore"] * df["DTIRatio"]
        new_cols.append("creditscore_x_dti")

    # 4. creditscore_x_interest (CreditScore * InterestRate)
    if "CreditScore" in df.columns and "InterestRate" in df.columns:
        df_engineered["creditscore_x_interest"] = df["CreditScore"] * df["InterestRate"]
        new_cols.append("creditscore_x_interest")

    # 5. months_employed_x_income (MonthsEmployed * Income)
    if "MonthsEmployed" in df.columns and "Income" in df.columns:
        df_engineered["months_employed_x_income"] = df["MonthsEmployed"] * df["Income"]
        new_cols.append("months_employed_x_income")

    # 6. low_income_x_poor_credit ((Income < 40000) & (CreditScore < 580))
    if "Income" in df.columns and "CreditScore" in df.columns:
        df_engineered["low_income_x_poor_credit"] = ((df["Income"] < 40000) & (df["CreditScore"] < 580)).astype(int)
        new_cols.append("low_income_x_poor_credit")

    # 7. poor_credit_x_high_dti ((CreditScore < 580) & (DTIRatio > 0.5))
    if "CreditScore" in df.columns and "DTIRatio" in df.columns:
        df_engineered["poor_credit_x_high_dti"] = ((df["CreditScore"] < 580) & (df["DTIRatio"] > 0.5)).astype(int)
        new_cols.append("poor_credit_x_high_dti")

    # 8. loanterm_x_interest (LoanTerm * InterestRate)
    if "LoanTerm" in df.columns and "InterestRate" in df.columns:
        df_engineered["loanterm_x_interest"] = df["LoanTerm"] * df["InterestRate"]
        new_cols.append("loanterm_x_interest")

    metadata = {
        "engineered_columns": new_cols,
        "feature_count": len(df_engineered.columns) - 1,
        "method": "loan_specific_v3_focused"
    }

    print(f"Loan Features — added exactly {len(new_cols)} domain features: {new_cols}")
    return df_engineered, metadata
