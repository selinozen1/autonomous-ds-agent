import json
import os
import pandas as pd


def load_dataset_config(config_path: str) -> dict:
    """
    Load a dataset configuration JSON file and return as dictionary.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Dataset config not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def adapt_dataset(df: pd.DataFrame, config: dict) -> dict:
    """
    Profile the dataset using the loaded config and auto-detected statistics.
    Returns a dataset_profile dictionary that drives routing decisions downstream.
    """
    target_column = config.get("target_column", "label")
    domain = config.get("domain", "generic")
    feature_policy = config.get("feature_policy", "generic")
    metric_policy = config.get("metric_policy", "imbalanced_classification")
    drop_columns = config.get("drop_columns", [])

    # Drop explicitly excluded columns (e.g. ID columns)
    if drop_columns:
        df = df.drop(columns=[c for c in drop_columns if c in df.columns], errors="ignore")
        print(f"[DatasetAdapter] Dropped columns: {drop_columns}")

    feature_df = df.drop(columns=[target_column], errors="ignore")

    # --- Column Type Profiling ---
    numeric_cols = feature_df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = feature_df.select_dtypes(include=["object", "category"]).columns.tolist()
    binary_like_cols = [
        col for col in numeric_cols
        if set(feature_df[col].dropna().unique()).issubset({0, 1})
    ]
    continuous_cols = [col for col in numeric_cols if col not in binary_like_cols]

    # --- Class Imbalance Detection ---
    is_imbalanced = False
    imbalance_ratio = None
    if target_column in df.columns:
        vc = df[target_column].value_counts()
        if len(vc) == 2:
            majority = vc.iloc[0]
            minority = vc.iloc[1]
            imbalance_ratio = round(majority / minority, 2)
            # Heavily imbalanced when majority is >10x the minority
            is_imbalanced = imbalance_ratio > 10.0

    # --- Task Type Detection (from config, fallback to column heuristic) ---
    task_type = config.get("task_type", "binary_classification")
    if task_type == "auto":
        if target_column in df.columns:
            n_unique = df[target_column].nunique()
            if n_unique == 2:
                task_type = "binary_classification"
            elif n_unique <= 20:
                task_type = "multiclass_classification"
            else:
                task_type = "regression"

    profile = {
        "dataset_name": config.get("dataset_name", "Unknown"),
        "target_column": target_column,
        "domain": domain,
        "task_type": task_type,
        "feature_policy": feature_policy,
        "metric_policy": metric_policy,
        "precision_floor": config.get("precision_floor", 0.55),
        "recall_target": config.get("recall_target", 0.80),
        "target_metric": config.get("target_metric", 0.80),
        "max_retries": config.get("max_retries", 4),
        "report_path": config.get("report_path", "outputs/reports/final_report.txt"),
        "precision_tolerance_ratio": config.get("precision_tolerance_ratio", 0.85),
        "min_precision_floor": config.get("min_precision_floor", 0.35),
        "recall_margin": config.get("recall_margin", 0.005),
        "tie_epsilon": config.get("tie_epsilon", 0.003),
        "drop_columns": drop_columns,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "binary_like_cols": binary_like_cols,
        "continuous_cols": continuous_cols,
        "n_rows": len(df),
        "n_features": len(feature_df.columns),
        "is_imbalanced": is_imbalanced,
        "imbalance_ratio": imbalance_ratio,
    }

    # Dynamically inject the precision floor into deterministic_models to override hardcoded values
    try:
        import tools.deterministic_models
        tools.deterministic_models.PRECISION_FLOOR = profile["precision_floor"]
        print(f"[DatasetAdapter] Dynamically set tools.deterministic_models.PRECISION_FLOOR to {profile['precision_floor']}")
    except Exception as e:
        print(f"[DatasetAdapter] Failed to set tools.deterministic_models.PRECISION_FLOOR: {e}")

    print(f"[DatasetAdapter] Dataset: {profile['dataset_name']}")
    print(f"[DatasetAdapter] Domain: {domain} | Task: {task_type} | Feature Policy: {feature_policy}")
    print(f"[DatasetAdapter] Rows: {profile['n_rows']} | Features: {profile['n_features']}")
    print(f"[DatasetAdapter] Imbalanced: {is_imbalanced} (ratio={imbalance_ratio})")
    print(f"[DatasetAdapter] Continuous cols ({len(continuous_cols)}): {continuous_cols[:5]}{'...' if len(continuous_cols) > 5 else ''}")
    print(f"[DatasetAdapter] Categorical cols ({len(categorical_cols)}): {categorical_cols}")

    return profile
