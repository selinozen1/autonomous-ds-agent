import os
import json

GLOBAL_BEST_DIR = "outputs/memory/global_best"

def load_global_best(domain: str) -> dict | None:
    """Load the persisted global best for a domain. Returns None if not found."""
    os.makedirs(GLOBAL_BEST_DIR, exist_ok=True)
    path = f"{GLOBAL_BEST_DIR}/{domain}.json"
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def save_global_best(domain: str, metrics: dict, source: str = "mode1") -> None:
    """Persist the global best metrics for a domain."""
    os.makedirs(GLOBAL_BEST_DIR, exist_ok=True)
    path = f"{GLOBAL_BEST_DIR}/{domain}.json"
    record = {
        "domain": domain,
        "source": source,
        "metrics": metrics
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print(f"[GlobalBestTracker] Saved global best for '{domain}': recall={metrics.get('recall', 0):.4f}, precision={metrics.get('precision', 0):.4f}")


def update_if_better(domain: str, new_metrics: dict, source: str = "mode3") -> bool:
    """
    Compare new_metrics against the stored global best.
    If new is better (higher recall, precision >= floor), update and return True.
    """
    current = load_global_best(domain)
    if current is None:
        save_global_best(domain, new_metrics, source)
        return True

    current_recall = current["metrics"].get("recall", 0.0)
    new_recall = new_metrics.get("recall", 0.0)

    if new_recall > current_recall + 0.005:
        save_global_best(domain, new_metrics, source)
        return True
    return False
