import pandas as pd
import os

def load_csv(path: str) -> pd.DataFrame:
    """
    Loads a CSV file into a pandas DataFrame.
    Raises FileNotFoundError if the file doesn't exist.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found at: {path}")
    return pd.read_csv(path)
