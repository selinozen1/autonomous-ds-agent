from tools.deterministic_preprocessing import preprocess_dataframe
from tools.generic_preprocessing import generic_preprocess


class PreprocessingAgent:
    def preprocess(self, df, dataset_profile: dict = None):
        """
        Route to churn-specific or generic preprocessing based on dataset profile.
        """
        profile = dataset_profile or {}
        feature_policy = profile.get("feature_policy", "churn_specific")
        target_column = profile.get("target_column", "churn")

        if feature_policy == "churn_specific":
            return preprocess_dataframe(df, target_column=target_column)
        else:
            return generic_preprocess(df, target_column=target_column)
