import numpy as np
import pandas as pd


def generic_select_features(df: pd.DataFrame, target_column: str = "label") -> tuple[pd.DataFrame, dict]:
    """
    Domain-agnostic feature engineering and correlation-based feature selection.
    - Applies optional log transform for skewed positive-only numeric columns.
    - Drops highly correlated features (>0.95).
    - No churn/banking column assumptions.
    """
    target = df[target_column].copy().reset_index(drop=True)
    features_df = df.drop(columns=[target_column]).copy()

    engineered_columns = []

    # --- Optional Log Transform for Skewed Positive Columns ---
    numeric_cols = features_df.select_dtypes(include=["number"]).columns.tolist()
    binary_like = [
        col for col in numeric_cols
        if set(features_df[col].dropna().unique()).issubset({0, 1})
    ]
    candidate_log_cols = [col for col in numeric_cols if col not in binary_like]

    for col in candidate_log_cols:
        col_data = features_df[col].dropna()
        if (col_data > 0).all():  # Only log-transform strictly positive columns
            skewness = float(col_data.skew())
            if abs(skewness) > 1.5:
                log_col_name = f"{col}_log"
                features_df[log_col_name] = np.log1p(features_df[col].clip(lower=0))
                engineered_columns.append(log_col_name)

    # --- Correlation-based Feature Dropping ---
    numeric_df = features_df.select_dtypes(include=["int64", "float64", "int32", "float32"])
    corr_matrix = numeric_df.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > 0.95)]

    selected_features = features_df.drop(columns=to_drop, errors="ignore")
    final_df = pd.concat([selected_features.reset_index(drop=True), target], axis=1)
    assert target_column in final_df.columns

    metadata = {
        "engineered_columns": engineered_columns,
        "dropped_columns": to_drop,
        "feature_count": selected_features.shape[1],
    }

    print("Generic Features — engineered:", engineered_columns)
    print("Generic Features — dropped (high corr):", to_drop)
    print("Generic Features — final count:", selected_features.shape[1])

    return final_df, metadata
