from tools.deterministic_features import select_features
from tools.generic_features import generic_select_features
from tools.loan_specific_features import loan_select_features


class FeatureAgent:
    def select_features(self, df, dataset_profile: dict = None):
        """
        Route to churn-specific or generic feature engineering based on dataset profile.
        """
        profile = dataset_profile or {}
        domain = profile.get("domain", "generic")
        feature_policy = profile.get("feature_policy", "generic")
        target_column = profile.get("target_column", "churn")

        if feature_policy == "churn_specific" or domain == "churn":
            return select_features(df, target_column=target_column)
        elif feature_policy == "loan_specific" or domain == "loan":
            return loan_select_features(df, target_column=target_column)
        else:
            return generic_select_features(df, target_column=target_column)
