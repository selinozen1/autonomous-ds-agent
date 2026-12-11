from sklearn.metrics import confusion_matrix

from tools.metrics import calculate_classification_metrics


def evaluate_predictions(y_test, y_pred) -> tuple[dict, dict]:
    """
    Deterministically evaluate predictions and print the summary.
    """
    metrics = calculate_classification_metrics(y_test, y_pred)
    class_distribution = {
        int(k): round(float(v), 4) for k, v in y_test.value_counts(normalize=True).items()
    }
    positive_class_recall = float((y_pred[y_test == 1] == 1).sum()) / float((y_test == 1).sum())
    metrics["recall"] = round(positive_class_recall, 4)
    metrics["positive_class_recall"] = round(positive_class_recall, 4)

    print("Evaluation metrics:")
    for key, value in metrics.items():
        if key == "confusion_matrix":
            continue
        print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:")
    for row in cm.tolist():
        print(row)

    meta = {
        "main_metric": metrics["f1_score"],
        "class_distribution": class_distribution,
    }
    return metrics, meta

#rapora ve critice gider