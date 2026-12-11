import pandas as pd
import numpy as np
import json
from sklearn.preprocessing import StandardScaler

def loan_select_features(df: pd.DataFrame, target_column: str = "Default") -> tuple[pd.DataFrame, dict]:
    """
    Dedicated Loan-specific feature engineering module.
    Loads and samples the raw dataset to obtain unscaled values for flags, buckets,
    and ratios, aligns them with the processed df, and scales the resulting continuous variables.
    """
    # 1. Load configuration to find the raw dataset path
    try:
        with open("config/datasets/loan_config.json", "r") as f:
            config = json.load(f)
        raw_path = config.get("dataset_path", "C:/Users/Selin/Downloads/Loan_default.csv/Loan_default.csv")
    except Exception:
        raw_path = "C:/Users/Selin/Downloads/Loan_default.csv/Loan_default.csv"

    # 2. Load the raw unscaled dataset and apply identical stratified sampling
    try:
        df_raw = pd.read_csv(raw_path)
    except Exception as e:
        print(f"Error loading raw dataset from {raw_path}: {e}")
        # Fallback: if load fails, just use the scaled df as base
        df_raw = df.copy()

    df_raw = df_raw.drop_duplicates().reset_index(drop=True)
    MAX_ROWS_BEFORE_SAMPLE = 100_000
    SAMPLE_RANDOM_STATE = 42
    
    if len(df_raw) > MAX_ROWS_BEFORE_SAMPLE:
        original_size = len(df_raw)
        df_raw = df_raw.groupby(target_column, group_keys=False).apply(
            lambda g: g.sample(
                n=int(MAX_ROWS_BEFORE_SAMPLE * len(g) / original_size),
                random_state=SAMPLE_RANDOM_STATE
            )
        ).reset_index(drop=True)

    # Verify length alignment
    if len(df_raw) != len(df):
        print(f"Warning: df_raw length ({len(df_raw)}) does not match df length ({len(df)}). Using raw as base.")

    df_engineered = df.copy()
    new_cols = []
    epsilon = 1e-5

    # --- A. Continuous Features & Interactions (Computed on Unscaled values) ---
    if "LoanAmount" in df_raw.columns and "Income" in df_raw.columns:
        df_engineered["loan_to_income_ratio"] = df_raw["LoanAmount"] / (df_raw["Income"] + epsilon)
        new_cols.append("loan_to_income_ratio")
        
        df_engineered["income_to_loan_ratio"] = df_raw["Income"] / (df_raw["LoanAmount"] + epsilon)
        new_cols.append("income_to_loan_ratio")

    if "CreditScore" in df_raw.columns and "DTIRatio" in df_raw.columns:
        df_engineered["creditscore_x_dti"] = df_raw["CreditScore"] * df_raw["DTIRatio"]
        new_cols.append("creditscore_x_dti")

    if "CreditScore" in df_raw.columns and "InterestRate" in df_raw.columns:
        df_engineered["creditscore_x_interest"] = df_raw["CreditScore"] * df_raw["InterestRate"]
        new_cols.append("creditscore_x_interest")

    if "LoanTerm" in df_raw.columns and "InterestRate" in df_raw.columns:
        df_engineered["loanterm_x_interest"] = df_raw["LoanTerm"] * df_raw["InterestRate"]
        new_cols.append("loanterm_x_interest")

    if "MonthsEmployed" in df_raw.columns and "Income" in df_raw.columns:
        df_engineered["months_employed_x_income"] = df_raw["MonthsEmployed"] * df_raw["Income"]
        new_cols.append("months_employed_x_income")

    if "NumCreditLines" in df_raw.columns and "DTIRatio" in df_raw.columns:
        df_engineered["numcreditlines_x_dti"] = df_raw["NumCreditLines"] * df_raw["DTIRatio"]
        new_cols.append("numcreditlines_x_dti")

    if "LoanAmount" in df_raw.columns and "DTIRatio" in df_raw.columns:
        df_engineered["loanamount_x_dti"] = df_raw["LoanAmount"] * df_raw["DTIRatio"]
        new_cols.append("loanamount_x_dti")

    if "LoanAmount" in df_raw.columns and "CreditScore" in df_raw.columns:
        df_engineered["loanamount_x_creditscore"] = df_raw["LoanAmount"] * df_raw["CreditScore"]
        new_cols.append("loanamount_x_creditscore")

    # --- B. Flag Features (Binary Indicators) ---
    if "CreditScore" in df_raw.columns:
        df_engineered["poor_credit_flag"] = (df_raw["CreditScore"] < 580).astype(int)
        new_cols.append("poor_credit_flag")

    if "Income" in df_raw.columns:
        df_engineered["low_income_flag"] = (df_raw["Income"] < 40000).astype(int)
        new_cols.append("low_income_flag")

    if "MonthsEmployed" in df_raw.columns:
        df_engineered["short_employment_flag"] = (df_raw["MonthsEmployed"] < 12).astype(int)
        new_cols.append("short_employment_flag")

    if "DTIRatio" in df_raw.columns:
        df_engineered["high_dti_flag"] = (df_raw["DTIRatio"] > 0.5).astype(int)
        new_cols.append("high_dti_flag")

    if "InterestRate" in df_raw.columns:
        df_engineered["low_interest_flag"] = (df_raw["InterestRate"] < 10.0).astype(int)
        new_cols.append("low_interest_flag")

    # --- C. Flag Interactions ---
    if "CreditScore" in df_raw.columns and "Income" in df_raw.columns:
        df_engineered["poor_credit_x_low_income"] = (
            (df_raw["CreditScore"] < 580) & (df_raw["Income"] < 40000)
        ).astype(int)
        new_cols.append("poor_credit_x_low_income")

    if "CreditScore" in df_raw.columns and "DTIRatio" in df_raw.columns:
        df_engineered["poor_credit_x_high_dti"] = (
            (df_raw["CreditScore"] < 580) & (df_raw["DTIRatio"] > 0.5)
        ).astype(int)
        new_cols.append("poor_credit_x_high_dti")

    if "MonthsEmployed" in df_raw.columns and "DTIRatio" in df_raw.columns:
        df_engineered["short_employment_x_dti"] = (
            (df_raw["MonthsEmployed"] < 12).astype(int) * df_raw["DTIRatio"]
        )
        new_cols.append("short_employment_x_dti")

    if "CreditScore" in df_raw.columns and "InterestRate" in df_raw.columns:
        df_engineered["poor_credit_x_low_interest"] = (
            (df_raw["CreditScore"] < 580) & (df_raw["InterestRate"] < 10.0)
        ).astype(int)
        new_cols.append("poor_credit_x_low_interest")

    if "MonthsEmployed" in df_raw.columns and "Income" in df_raw.columns:
        df_engineered["short_employment_x_low_income"] = (
            (df_raw["MonthsEmployed"] < 12) & (df_raw["Income"] < 40000)
        ).astype(int)
        new_cols.append("short_employment_x_low_income")

    if "Income" in df_raw.columns and "DTIRatio" in df_raw.columns:
        df_engineered["low_income_x_high_dti"] = (
            (df_raw["Income"] < 40000) & (df_raw["DTIRatio"] > 0.5)
        ).astype(int)
        new_cols.append("low_income_x_high_dti")

    if "Income" in df_raw.columns and "LoanAmount" in df_raw.columns:
        df_engineered["low_income_x_large_loan"] = (
            (df_raw["Income"] < 40000) & (df_raw["LoanAmount"] > 150000)
        ).astype(int)
        new_cols.append("low_income_x_large_loan")

    # --- D. Bucket Features (Ordinal) ---
    if "InterestRate" in df_raw.columns:
        df_engineered["interestrate_bucket"] = pd.cut(
            df_raw["InterestRate"],
            bins=[-1.0, 9.99, 18.0, np.inf],
            labels=[0, 1, 2]
        ).astype(int)
        new_cols.append("interestrate_bucket")

    if "CreditScore" in df_raw.columns:
        df_engineered["creditscore_bucket"] = pd.cut(
            df_raw["CreditScore"],
            bins=[0, 579, 669, 739, 799, np.inf],
            labels=[0, 1, 2, 3, 4]
        ).astype(int)
        new_cols.append("creditscore_bucket")

    if "Income" in df_raw.columns:
        df_engineered["income_bucket"] = pd.cut(
            df_raw["Income"],
            bins=[0, 39999, 79999, np.inf],
            labels=[0, 1, 2]
        ).astype(int)
        new_cols.append("income_bucket")

    if "MonthsEmployed" in df_raw.columns:
        df_engineered["employment_length_bucket"] = pd.cut(
            df_raw["MonthsEmployed"],
            bins=[-1, 11, 35, np.inf],
            labels=[0, 1, 2]
        ).astype(int)
        new_cols.append("employment_length_bucket")

    if "DTIRatio" in df_raw.columns:
        df_engineered["dti_bucket"] = pd.cut(
            df_raw["DTIRatio"],
            bins=[-1.0, 0.299, 0.499, np.inf],
            labels=[0, 1, 2]
        ).astype(int)
        new_cols.append("dti_bucket")

    # --- D.1 Bucket Interactions ---
    if "creditscore_bucket" in df_engineered.columns and "interestrate_bucket" in df_engineered.columns:
        df_engineered["creditscore_x_interest_bucket"] = df_engineered["creditscore_bucket"] * 10 + df_engineered["interestrate_bucket"]
        new_cols.append("creditscore_x_interest_bucket")

    if "income_bucket" in df_engineered.columns and "employment_length_bucket" in df_engineered.columns:
        df_engineered["income_x_employment_bucket"] = df_engineered["income_bucket"] * 10 + df_engineered["employment_length_bucket"]
        new_cols.append("income_x_employment_bucket")

    # --- E. Scale Continuous and Ordinal features created ---
    scale_cols = [
        "loan_to_income_ratio", "income_to_loan_ratio", "creditscore_x_dti",
        "creditscore_x_interest", "loanterm_x_interest", "months_employed_x_income",
        "numcreditlines_x_dti", "short_employment_x_dti",
        "loanamount_x_dti", "loanamount_x_creditscore",
        "creditscore_bucket", "income_bucket", "employment_length_bucket", "dti_bucket",
        "interestrate_bucket", "creditscore_x_interest_bucket", "income_x_employment_bucket"
    ]
    
    # Keep only columns that exist
    scale_cols = [c for c in scale_cols if c in df_engineered.columns]
    
    if scale_cols:
        scaler = StandardScaler()
        df_engineered[scale_cols] = scaler.fit_transform(df_engineered[scale_cols])

    metadata = {
        "engineered_columns": new_cols,
        "feature_count": len(df_engineered.columns) - 1,
        "method": "loan_specific_v4_dedicated"
    }

    print(f"Loan Features — added exactly {len(new_cols)} domain features: {new_cols}")
    return df_engineered, metadata
