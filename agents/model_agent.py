from tools.deterministic_models import run_strategy


class ModelAgent:
    def train_model(self, df, strategy: str = "baseline", feedback: str = None, df_raw=None, target_column: str = None) -> dict:
        return run_strategy(df, strategy, df_raw=df_raw, feedback=feedback, target_column=target_column)

#baseline
#imbalance_aware
#combined_best
#advanced_ensemble
#cost_sensitive_strategy        
#strateji modele gider