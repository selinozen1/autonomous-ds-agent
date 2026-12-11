import pandas as pd
from sklearn.preprocessing import StandardScaler

# Maximum rows before we apply stratified sampling for performance
MAX_ROWS_BEFORE_SAMPLE = 100_000
SAMPLE_RANDOM_STATE = 42


def generic_preprocess(df: pd.DataFrame, target_column: str = "label") -> tuple[pd.DataFrame, dict]:
    """
    Domain-agnostic preprocessing pipeline.
    - No churn/banking-specific assumptions.
    - Suitable for any binary classification dataset (e.g. fraud, medical, etc.)
    - Auto-samples large datasets (>50K rows) to keep training times manageable.
    """
    df = df.drop_duplicates().reset_index(drop=True)

    # --- Large Dataset Sampling ---
    was_sampled = False
    original_size = len(df)
    if len(df) > MAX_ROWS_BEFORE_SAMPLE:
        print(f"Generic Preprocessing — large dataset detected ({len(df):,} rows). "
              f"Stratified sampling down to {MAX_ROWS_BEFORE_SAMPLE:,} rows...")
        df = df.groupby(target_column, group_keys=False).apply(
            lambda g: g.sample(
                n=int(MAX_ROWS_BEFORE_SAMPLE * len(g) / original_size),
                random_state=SAMPLE_RANDOM_STATE
            )
        ).reset_index(drop=True)
        was_sampled = True
        print(f"Generic Preprocessing — after sampling: {len(df):,} rows")

    target = df[target_column].copy().reset_index(drop=True)
    features_df = df.drop(columns=[target_column]).copy()

    engineered_columns = []

    # --- Handle Missing Values ---
    for col in features_df.columns:
        if pd.api.types.is_numeric_dtype(features_df[col]):
            features_df[col] = features_df[col].fillna(features_df[col].median())
        else:
            mode = features_df[col].mode(dropna=True)
            fill_val = mode.iloc[0] if not mode.empty else "unknown"
            features_df[col] = features_df[col].fillna(fill_val)

    # --- ID Detection & High Cardinality Drop ---
    categorical_cols = features_df.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in categorical_cols:
        n_unique = features_df[col].nunique()
        # Rule: If unique values > 90% of rows AND unique > 50, it's likely an ID
        if n_unique > 50 and n_unique > 0.9 * len(features_df):
            print(f"Generic Preprocessing — Dropping high-cardinality ID column: {col} ({n_unique} unique)")
            features_df = features_df.drop(columns=[col])

    # --- One-hot Encode Categorical Columns ---
    categorical_cols = features_df.select_dtypes(include=["object", "category"]).columns.tolist()
    if categorical_cols:
        features_df = pd.get_dummies(features_df, columns=categorical_cols, drop_first=True)

    # --- Scale Continuous (non-binary) Numeric Columns ---
    numeric_cols = features_df.select_dtypes(include=["number"]).columns.tolist()
    binary_like = [
        col for col in numeric_cols
        if set(features_df[col].dropna().unique()).issubset({0, 1})
    ]
    scale_cols = [col for col in numeric_cols if col not in binary_like]

    if scale_cols:
        scaler = StandardScaler()
        features_df[scale_cols] = scaler.fit_transform(features_df[scale_cols])

    processed_df = pd.concat([features_df.reset_index(drop=True), target], axis=1)
    assert target_column in processed_df.columns

    metadata = {
        "engineered_columns": engineered_columns,
        "scaled_columns": scale_cols,
        "feature_count": features_df.shape[1],
        "was_sampled": was_sampled,
        "original_size": original_size,
        "sampled_size": len(df),
    }

    print("Generic Preprocessing — scaled columns:", len(scale_cols))
    print("Generic Preprocessing — feature count:", features_df.shape[1])

    return processed_df, metadata
