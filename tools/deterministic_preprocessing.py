import pandas as pd
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.cluster import KMeans

#veri modele hazır hale gelir
def preprocess_dataframe(df: pd.DataFrame, target_column: str = "churn") -> tuple[pd.DataFrame, dict]:
    """
    Deterministic preprocessing for the churn dataset.
    """
    df = df.drop_duplicates().reset_index(drop=True)
    target = df[target_column].copy().reset_index(drop=True)  #hedef sütun ayrılır
    features_df = df.drop(columns=[target_column]).copy()
    
    if "customer_id" in features_df.columns:
        features_df = features_df.drop(columns=["customer_id"])

    engineered_columns = []
    if {"balance"}.issubset(features_df.columns):
        features_df["balance_zero"] = (features_df["balance"] == 0).astype(int)
        engineered_columns.append("balance_zero")
    if {"age"}.issubset(features_df.columns):
        features_df["is_senior"] = (features_df["age"] >= 45).astype(int)
        engineered_columns.append("is_senior")
    if {"products_number", "tenure"}.issubset(features_df.columns):
        features_df["products_per_tenure"] = (
            features_df["products_number"] / (features_df["tenure"].abs() + 1)
        )
        engineered_columns.append("products_per_tenure")
    if {"estimated_salary", "balance"}.issubset(features_df.columns):
        features_df["salary_balance_ratio"] = (
            features_df["estimated_salary"] / (features_df["balance"].abs() + 1)
        )
        engineered_columns.append("salary_balance_ratio")
    if {"active_member", "credit_card"}.issubset(features_df.columns):
        features_df["inactive_credit_card"] = (
            (features_df["active_member"] == 0) & (features_df["credit_card"] == 1)
        ).astype(int)
        engineered_columns.append("inactive_credit_card")
    if {"active_member", "products_number"}.issubset(features_df.columns):
        features_df["active_by_products"] = (
            features_df["active_member"] * features_df["products_number"]
        )
        engineered_columns.append("active_by_products")

    # --- ADVANCED FEATURE ENGINEERING ---
    # 1. KMeans Clustering (Behavioral Archetypes)
    cluster_cols = ["balance", "estimated_salary", "credit_score", "age"]
    if set(cluster_cols).issubset(features_df.columns):
        # Temporarily fill na and scale for KMeans
        temp_df = features_df[cluster_cols].copy()
        for c in cluster_cols:
            temp_df[c] = temp_df[c].fillna(temp_df[c].median())
        scaler = StandardScaler()
        scaled_temp = scaler.fit_transform(temp_df)
        
        kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(scaled_temp)
        
        features_df["behavioral_cluster"] = clusters
        engineered_columns.append("behavioral_cluster")

    # 2. Polynomial Features (Non-linear triggers)
    poly_cols = ["age", "balance"]
    if set(poly_cols).issubset(features_df.columns):
        temp_poly = features_df[poly_cols].copy()
        for c in poly_cols:
            temp_poly[c] = temp_poly[c].fillna(temp_poly[c].median())
            
        poly = PolynomialFeatures(degree=2, include_bias=False)
        poly_features = poly.fit_transform(temp_poly)
        
        # poly.get_feature_names_out() returns names like 'age', 'balance', 'age^2', 'age balance', 'balance^2'
        feature_names = poly.get_feature_names_out(poly_cols)
        
        # We only want the new interaction/squared terms (skipping the original 'age' and 'balance')
        for i, name in enumerate(feature_names):
            if name not in poly_cols:
                # Clean up the name (e.g. 'age^2' -> 'age_squared', 'age balance' -> 'age_x_balance')
                clean_name = name.replace("^2", "_squared").replace(" ", "_x_")
                features_df[clean_name] = poly_features[:, i]
                engineered_columns.append(clean_name)
    # ------------------------------------

    for col in features_df.columns:
        if pd.api.types.is_numeric_dtype(features_df[col]):
            features_df[col] = features_df[col].fillna(features_df[col].median())
        else:
            mode = features_df[col].mode(dropna=True)
            fill_value = mode.iloc[0] if not mode.empty else "unknown"
            features_df[col] = features_df[col].fillna(fill_value)

    features_df = pd.get_dummies(features_df, drop_first=True)  #kategorik sütunlar sayısala çeviriliyor

    numeric_cols = features_df.select_dtypes(include=["number"]).columns.tolist()
    binary_like_cols = [
        col for col in numeric_cols if set(features_df[col].dropna().unique()).issubset({0, 1})
    ]
    scale_cols = [col for col in numeric_cols if col not in binary_like_cols]

    if scale_cols:
        scaler = StandardScaler()
        features_df[scale_cols] = scaler.fit_transform(features_df[scale_cols])

    processed_df = pd.concat([features_df.reset_index(drop=True), target], axis=1)  #dataframe oluşturur
    assert target_column in processed_df.columns

    metadata = {
        "engineered_columns": engineered_columns,
        "scaled_columns": scale_cols,
        "feature_count": features_df.shape[1],
    }

    print("Preprocessing engineered columns:", engineered_columns)
    print("Preprocessing scaled columns:", scale_cols)
    print("Preprocessing feature count:", features_df.shape[1])

    return processed_df, metadata
