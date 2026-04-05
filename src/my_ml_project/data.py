import pandas as pd
from pathlib import Path


def load_csv(filepath: str | Path) -> pd.DataFrame:
    """Load a CSV file and return a DataFrame."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"No file found at: {path}")
    return pd.read_csv(path)


def split_features_target(
    df: pd.DataFrame,
    target_column: str
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a DataFrame into features X and target y."""
    if target_column not in df.columns:
        raise ValueError(f"Column '{target_column}' not in DataFrame")
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y