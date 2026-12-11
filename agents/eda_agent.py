from tools.deterministic_eda import run_eda

class EDAAgent:
    def analyze(self, df):
        return run_eda(df)
