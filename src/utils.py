"""Metric and submission helpers."""
import numpy as np
import pandas as pd


def pearson(y_true, y_pred) -> float:
    """Competition metric. Returns 0.0 when either side is constant (undefined correlation)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.std() == 0 or y_pred.std() == 0:
        return 0.0
    return float(np.corrcoef(y_true, y_pred)[0, 1])


def blend(first, second, weight: float) -> np.ndarray:
    """`weight` of `first` plus `1 - weight` of `second`, each scaled to zero mean and unit spread first.

    Models predict on different scales, so without the scaling the weight would mostly reflect
    which model produces larger numbers. Only the predictions are used, never the true values.
    """
    def standardize(p):
        p = np.asarray(p, dtype=np.float64)
        return (p - p.mean()) / p.std()

    return weight * standardize(first) + (1 - weight) * standardize(second)


def write_submission(ids, predictions, path) -> pd.DataFrame:
    sub = pd.DataFrame({"ID": ids, "prediction": predictions})
    sub.to_csv(path, index=False)
    return sub


def memory_mb(df: pd.DataFrame) -> float:
    return df.memory_usage(deep=True).sum() / 1024**2


def cv_table(results: dict) -> pd.DataFrame:
    """One row per candidate: its score on every fold, the mean and the worst fold."""
    table = pd.DataFrame(results).T
    table.columns = [f"fold {k}" for k in range(1, table.shape[1] + 1)]
    return table.assign(mean=table.mean(axis=1), worst=table.min(axis=1))


def best_candidate(table: pd.DataFrame, reference):
    """The candidate with the highest mean among those whose worst fold is no worse than the reference's.

    A higher average bought by collapsing in one period is not accepted.
    """
    safe = table[table["worst"] >= table.loc[reference, "worst"]]
    return safe["mean"].idxmax()
