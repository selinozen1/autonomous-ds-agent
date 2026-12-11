import pandas as pd

#veriyi tanıma aşaması
def run_eda(df: pd.DataFrame) -> dict:
    """
    Run a deterministic EDA summary and print the key diagnostics.
    """
    summary = {
        "shape": tuple(df.shape),
        "head": df.head().copy(),
        "missing_values": df.isna().sum().to_dict(),
        "describe": df.describe(include="all").transpose(),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
    }

    print(f"EDA shape: {summary['shape']}")
    print("EDA head:")
    print(summary["head"].to_string())
    print("EDA missing values:")
    print(summary["missing_values"])
    print("EDA dtypes:")
    print(summary["dtypes"])
    print("EDA describe:")
    print(summary["describe"].to_string())

    return summary
