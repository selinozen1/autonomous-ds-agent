from tools.deterministic_evaluation import evaluate_predictions


class EvaluationAgent:
    def evaluate_model(self, y_test, y_pred):
        return evaluate_predictions(y_test, y_pred)

#metrikler hesaplanıyor
#model çıktısı metriklere çevrilir