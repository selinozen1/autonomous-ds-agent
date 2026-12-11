import pandas as pd
import numpy as np

# --- Feature Templates ---

def age_30_45_flag(df: pd.DataFrame) -> pd.DataFrame:
    """Flag for the high-risk age segment 30-45 (Churn specific)."""
    if 'Age' in df.columns:
        df['feat_age_30_45'] = df['Age'].apply(lambda x: 1 if 30 <= x <= 45 else 0)
    return df

def age_30_45_x_active_member(df: pd.DataFrame) -> pd.DataFrame:
    """Interaction between age segment and active membership (Churn specific)."""
    if 'Age' in df.columns and 'IsActiveMember' in df.columns:
        df['feat_age_30_45_x_active'] = ((df['Age'] >= 30) & (df['Age'] <= 45)).astype(int) * df['IsActiveMember']
    return df

def balance_salary_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """Ratio of balance to estimated salary (Churn specific)."""
    if 'Balance' in df.columns and 'EstimatedSalary' in df.columns:
        df['feat_balance_salary_ratio'] = df['Balance'] / (df['EstimatedSalary'] + 1)
    return df

def tenure_by_age(df: pd.DataFrame) -> pd.DataFrame:
    """Tenure divided by Age to capture loyalty intensity (Churn specific)."""
    if 'Tenure' in df.columns and 'Age' in df.columns:
        df['feat_tenure_age_ratio'] = df['Tenure'] / (df['Age'] + 1)
    return df

def amount_log(df: pd.DataFrame) -> pd.DataFrame:
    """Log transformation of Amount (Generic/Fraud)."""
    if 'Amount' in df.columns:
        df['feat_amount_log'] = np.log1p(df['Amount'])
    return df

def time_hour(df: pd.DataFrame) -> pd.DataFrame:
    """Extract hour from Time column (Fraud specific)."""
    if 'Time' in df.columns:
        df['feat_hour'] = (df['Time'] // 3600) % 24
    return df



# --- Weighting Policies ---



# --- Threshold Strategies ---



# --- Loan Specific Templates ---

def loan_to_income_ratio(df: pd.DataFrame) -> pd.DataFrame:
    if 'LoanAmount' in df.columns and 'Income' in df.columns:
        df['feat_loan_to_income_ratio'] = df['LoanAmount'] / (df['Income'] + 1e-5)
    return df

def income_to_loan_ratio(df: pd.DataFrame) -> pd.DataFrame:
    if 'LoanAmount' in df.columns and 'Income' in df.columns:
        df['feat_income_to_loan_ratio'] = df['Income'] / (df['LoanAmount'] + 1e-5)
    return df

def interest_to_income_pressure(df: pd.DataFrame) -> pd.DataFrame:
    if 'InterestRate' in df.columns and 'Income' in df.columns:
        df['feat_interest_to_income_pressure'] = df['InterestRate'] / (df['Income'] + 1e-5)
    return df

def creditscore_x_dti(df: pd.DataFrame) -> pd.DataFrame:
    if 'CreditScore' in df.columns and 'DTIRatio' in df.columns:
        df['feat_creditscore_x_dti'] = df['CreditScore'] * df['DTIRatio']
    return df

def creditscore_x_interest(df: pd.DataFrame) -> pd.DataFrame:
    if 'CreditScore' in df.columns and 'InterestRate' in df.columns:
        df['feat_creditscore_x_interest'] = df['CreditScore'] * df['InterestRate']
    return df

def loanterm_x_interest(df: pd.DataFrame) -> pd.DataFrame:
    if 'LoanTerm' in df.columns and 'InterestRate' in df.columns:
        df['feat_loanterm_x_interest'] = df['LoanTerm'] * df['InterestRate']
    return df

def months_employed_x_income(df: pd.DataFrame) -> pd.DataFrame:
    if 'MonthsEmployed' in df.columns and 'Income' in df.columns:
        df['feat_months_employed_x_income'] = df['MonthsEmployed'] * df['Income']
    return df

def numcreditlines_x_dti(df: pd.DataFrame) -> pd.DataFrame:
    if 'NumCreditLines' in df.columns and 'DTIRatio' in df.columns:
        df['feat_numcreditlines_x_dti'] = df['NumCreditLines'] * df['DTIRatio']
    return df

def poor_credit_flag(df: pd.DataFrame) -> pd.DataFrame:
    if 'CreditScore' in df.columns:
        df['feat_poor_credit_flag'] = (df['CreditScore'] < 580).astype(int)
    return df

def low_income_flag(df: pd.DataFrame) -> pd.DataFrame:
    if 'Income' in df.columns:
        df['feat_low_income_flag'] = (df['Income'] < 40000).astype(int)
    return df

def short_employment_flag(df: pd.DataFrame) -> pd.DataFrame:
    if 'MonthsEmployed' in df.columns:
        df['feat_short_employment_flag'] = (df['MonthsEmployed'] < 12).astype(int)
    return df

def high_dti_flag(df: pd.DataFrame) -> pd.DataFrame:
    if 'DTIRatio' in df.columns:
        df['feat_high_dti_flag'] = (df['DTIRatio'] > 0.5).astype(int)
    return df

def poor_credit_x_low_income(df: pd.DataFrame) -> pd.DataFrame:
    if 'CreditScore' in df.columns and 'Income' in df.columns:
        df['feat_poor_credit_x_low_income'] = ((df['CreditScore'] < 580) & (df['Income'] < 40000)).astype(int)
    return df

def poor_credit_x_high_dti(df: pd.DataFrame) -> pd.DataFrame:
    if 'CreditScore' in df.columns and 'DTIRatio' in df.columns:
        df['feat_poor_credit_x_high_dti'] = ((df['CreditScore'] < 580) & (df['DTIRatio'] > 0.5)).astype(int)
    return df

def short_employment_x_dti(df: pd.DataFrame) -> pd.DataFrame:
    if 'MonthsEmployed' in df.columns and 'DTIRatio' in df.columns:
        df['feat_short_employment_x_dti'] = ((df['MonthsEmployed'] < 12)).astype(int) * df['DTIRatio']
    return df

def short_employment_x_low_income(df: pd.DataFrame) -> pd.DataFrame:
    if 'MonthsEmployed' in df.columns and 'Income' in df.columns:
        df['feat_short_employment_x_low_income'] = ((df['MonthsEmployed'] < 12) & (df['Income'] < 40000)).astype(int)
    return df

def low_income_x_high_dti(df: pd.DataFrame) -> pd.DataFrame:
    if 'Income' in df.columns and 'DTIRatio' in df.columns:
        df['feat_low_income_x_high_dti'] = ((df['Income'] < 40000) & (df['DTIRatio'] > 0.5)).astype(int)
    return df



def credit_risk_score(df: pd.DataFrame) -> pd.DataFrame:
    # A composite score: higher = more risk. Lower credit score increases risk.
    if all(c in df.columns for c in ['CreditScore', 'DTIRatio', 'InterestRate', 'LoanAmount', 'Income']):
        normalized_credit = (850 - df['CreditScore']) / 550.0  # approximate inverse normalization
        loan_inc_ratio = df['LoanAmount'] / (df['Income'] + 1e-5)
        df['feat_credit_risk_score'] = normalized_credit + df['DTIRatio'] + (df['InterestRate']/100.0) + loan_inc_ratio
    return df

def payment_pressure(df: pd.DataFrame) -> pd.DataFrame:
    # MonthlyDebtProxy / Income
    if all(c in df.columns for c in ['LoanAmount', 'InterestRate', 'Income']):
        monthly_debt_proxy = (df['LoanAmount'] * (df['InterestRate'] / 100.0)) / 12.0
        df['feat_payment_pressure'] = monthly_debt_proxy / ((df['Income'] / 12.0) + 1e-5)
    return df

def employment_income_stability(df: pd.DataFrame) -> pd.DataFrame:
    if 'MonthsEmployed' in df.columns and 'Income' in df.columns:
        df['feat_employment_income_stability'] = df['MonthsEmployed'] * df['Income']
    return df

def credit_capacity(df: pd.DataFrame) -> pd.DataFrame:
    if 'CreditScore' in df.columns and 'NumCreditLines' in df.columns:
        df['feat_credit_capacity'] = df['CreditScore'] / (df['NumCreditLines'] + 1)
    return df

def risk_bucket_interactions(df: pd.DataFrame) -> pd.DataFrame:
    # Combining buckets for CreditScore, DTIRatio, Income instead of binary flags
    if all(c in df.columns for c in ['CreditScore', 'DTIRatio', 'Income']):
        cs_bucket = pd.cut(df['CreditScore'], bins=[0, 580, 670, 740, 900], labels=[3, 2, 1, 0]).astype(float)
        dti_bucket = pd.cut(df['DTIRatio'], bins=[0, 0.3, 0.5, 1.0], labels=[0, 1, 2]).astype(float)
        inc_bucket = pd.cut(df['Income'], bins=[0, 40000, 80000, 1000000], labels=[2, 1, 0]).astype(float)
        df['feat_composite_risk_bucket'] = cs_bucket + dti_bucket + inc_bucket
    return df

def income_stability_score(df: pd.DataFrame) -> pd.DataFrame:
    if 'Income' in df.columns and 'MonthsEmployed' in df.columns:
        # User formula: normalized(Income) * normalized(MonthsEmployed + 1)
        inc_max = df['Income'].max() if df['Income'].max() > 0 else 1.0
        emp_max = df['MonthsEmployed'].max() + 1
        norm_inc = df['Income'] / inc_max
        norm_emp = (df['MonthsEmployed'] + 1) / emp_max
        df['feat_income_stability_score'] = norm_inc * norm_emp
    return df

def loan_affordability_score(df: pd.DataFrame) -> pd.DataFrame:
    if all(c in df.columns for c in ['Income', 'DTIRatio', 'LoanAmount']):
        # User formula: Income * (1 - DTIRatio) / (LoanAmount + 1)
        df['feat_loan_affordability_score'] = (df['Income'] * (1.0 - df['DTIRatio'])) / (df['LoanAmount'] + 1.0)
    return df

def debt_pressure_bucket(df: pd.DataFrame) -> pd.DataFrame:
    if 'DTIRatio' in df.columns:
        # User formula: low < 0.3, medium 0.3-0.5, high 0.5-0.7, extreme > 0.7
        bins = [-float('inf'), 0.3, 0.5, 0.7, float('inf')]
        # We assign numeric ordered values to help tree models
        labels = [0, 1, 2, 3] 
        df['feat_debt_pressure_bucket'] = pd.cut(df['DTIRatio'], bins=bins, labels=labels).astype(float)
    return df

FEATURE_REGISTRY = {
    "age_30_45_flag": {"func": age_30_45_flag, "domain": "churn"},
    "age_30_45_x_active_member": {"func": age_30_45_x_active_member, "domain": "churn"},
    "balance_salary_ratio": {"func": balance_salary_ratio, "domain": "churn"},
    "tenure_by_age": {"func": tenure_by_age, "domain": "churn"},
    "amount_log": {"func": amount_log, "domain": "generic"},
    "time_hour": {"func": time_hour, "domain": "fraud"},
    "loan_to_income_ratio": {"func": loan_to_income_ratio, "domain": "loan"},
    "income_to_loan_ratio": {"func": income_to_loan_ratio, "domain": "loan"},
    "interest_to_income_pressure": {"func": interest_to_income_pressure, "domain": "loan"},
    "creditscore_x_dti": {"func": creditscore_x_dti, "domain": "loan"},
    "creditscore_x_interest": {"func": creditscore_x_interest, "domain": "loan"},
    "loanterm_x_interest": {"func": loanterm_x_interest, "domain": "loan"},
    "months_employed_x_income": {"func": months_employed_x_income, "domain": "loan"},
    "numcreditlines_x_dti": {"func": numcreditlines_x_dti, "domain": "loan"},
    "poor_credit_flag": {"func": poor_credit_flag, "domain": "loan"},
    "low_income_flag": {"func": low_income_flag, "domain": "loan"},
    "short_employment_flag": {"func": short_employment_flag, "domain": "loan"},
    "high_dti_flag": {"func": high_dti_flag, "domain": "loan"},
    "poor_credit_x_low_income": {"func": poor_credit_x_low_income, "domain": "loan"},
    "poor_credit_x_high_dti": {"func": poor_credit_x_high_dti, "domain": "loan"},
    "short_employment_x_dti": {"func": short_employment_x_dti, "domain": "loan"},
    "short_employment_x_low_income": {"func": short_employment_x_low_income, "domain": "loan"},
    "low_income_x_high_dti": {"func": low_income_x_high_dti, "domain": "loan"},
    "credit_risk_score": {"func": credit_risk_score, "domain": "loan"},
    "payment_pressure": {"func": payment_pressure, "domain": "loan"},
    "employment_income_stability": {"func": employment_income_stability, "domain": "loan"},
    "credit_capacity": {"func": credit_capacity, "domain": "loan"},
    "risk_bucket_interactions": {"func": risk_bucket_interactions, "domain": "loan"},
    "income_stability_score": {"func": income_stability_score, "domain": "loan"},
    "loan_affordability_score": {"func": loan_affordability_score, "domain": "loan"},
    "debt_pressure_bucket": {"func": debt_pressure_bucket, "domain": "loan"},
}

WEIGHTING_REGISTRY = {
    "none": {"config": None, "domain": "generic"},
    "churn_age_risk_heavy": {
        "config": {"segment": "age_30_45", "multiplier": 2.0},
        "domain": "churn"
    },
    "fraud_high_amount_heavy": {
        "config": {"segment": "amount_high", "multiplier": 2.5},
        "domain": "fraud"
    },
    "generic_minority_boost": {
        "config": {"segment": "all_minority", "multiplier": 1.5},
        "domain": "generic"
    },
    "loan_default_minority_boost": {
        "config": {"segment": "all_minority", "multiplier": 1.5},
        "domain": "loan"
    },
    "poor_credit_heavy": {
        "config": {"segment": "poor_credit_flag", "multiplier": 2.0},
        "domain": "loan"
    },
    "low_income_heavy": {
        "config": {"segment": "low_income_flag", "multiplier": 2.0},
        "domain": "loan"
    },
    "short_employment_heavy": {
        "config": {"segment": "short_employment_flag", "multiplier": 2.0},
        "domain": "loan"
    },
    "credit_dti_risk_heavy": {
        "config": {"segment": "high_dti_flag", "multiplier": 2.5},
        "domain": "loan"
    }
}

THRESHOLD_STRATEGIES = {
    "default_0.50": {"val": 0.50, "domain": "generic"},
    "maximize_recall_under_precision_floor": {"val": "dynamic_pr_search", "domain": "generic"},
    "conservative_0.60": {"val": 0.60, "domain": "generic"},
    "maximize_recall_under_adaptive_precision_floor": {"val": "dynamic_pr_search", "domain": "loan"},
    "fine_grained_pr_threshold_search": {"val": "dynamic_pr_search", "domain": "loan"},
    "f2_oriented_threshold_search": {"val": "dynamic_pr_search", "domain": "loan"},
    "recall_at_precision_floor": {"val": "dynamic_pr_search", "domain": "loan"}
}
