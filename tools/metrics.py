from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

#metric hesaplama
def calculate_classification_metrics(y_true, y_pred) -> dict:
    """
    Calculates classification metrics: accuracy, precision, recall, f1-score.
    Uses average='binary' (assuming target is 1 for churn) to correctly report minority class metrics.
    """
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average='binary', zero_division=0),
        "recall": recall_score(y_true, y_pred, average='binary', zero_division=0),
        "f1_score": f1_score(y_true, y_pred, average='binary', zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist()
    }
