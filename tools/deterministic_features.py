import numpy as np
import pandas as pd


def select_features(df: pd.DataFrame, target_column: str = "churn") -> tuple[pd.DataFrame, dict]:
    """
    Deterministic feature engineering and correlation-based feature selection.
    """
    target = df[target_column].copy().reset_index(drop=True)
    features_df = df.drop(columns=[target_column]).copy()

    engineered_columns = []
    if {"balance", "age"}.issubset(features_df.columns):
        features_df["balance_age_interaction"] = features_df["balance"] * features_df["age"]
        engineered_columns.append("balance_age_interaction")
    if {"tenure", "products_number"}.issubset(features_df.columns):
        features_df["tenure_products_interaction"] = (
            features_df["tenure"] * features_df["products_number"]
        )
        engineered_columns.append("tenure_products_interaction")
    if {"credit_score", "age"}.issubset(features_df.columns):
        features_df["credit_age_interaction"] = features_df["credit_score"] * features_df["age"]
        engineered_columns.append("credit_age_interaction")
    if {"balance", "estimated_salary"}.issubset(features_df.columns):
        features_df["balance_salary_gap"] = (
            features_df["balance"] - features_df["estimated_salary"]
        )
        engineered_columns.append("balance_salary_gap")

    numeric_df = features_df.select_dtypes(include=["int64", "float64", "int32", "float32"])
    corr_matrix = numeric_df.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > 0.95)]

    selected_features = features_df.drop(columns=to_drop, errors="ignore")
    final_df = pd.concat([selected_features.reset_index(drop=True), target], axis=1)
    assert target_column in final_df.columns

    metadata = {
        "engineered_columns": engineered_columns,
        "dropped_columns": to_drop,
        "feature_count": selected_features.shape[1],
    }

    print("Feature engineering columns:", engineered_columns)
    print("Feature selection dropped columns:", to_drop)
    print("Feature selection final count:", selected_features.shape[1])

    return final_df, metadata
