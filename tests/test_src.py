"""Smoke check for src on synthetic data. Run from the repo root: python tests/test_src.py"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import (  # noqa: E402
    MARKET_COLS, TARGET, feature_columns, feature_matrix, load_test, load_train, prune_correlated, time_folds, time_split, x_columns,
)
from src.eda import adversarial_validation, drift_auc, minute_grid, redundant_pairs  # noqa: E402
from src.models import BASELINES, ChunkedStandardScaler, EarlyStoppedLGBM, cv_pearson, cv_pearson_by_trees, lightgbm, ridge  # noqa: E402
from src.utils import best_candidate, blend, cv_table, pearson, write_submission  # noqa: E402


def make_frame(n=5000, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-03-01", periods=n, freq="min")
    cols = MARKET_COLS + ["X1", "X2", "X3"]
    df = pd.DataFrame(rng.normal(size=(n, len(cols))).astype(np.float32), index=idx, columns=cols)
    signal = 0.8 * df["X1"] - 0.5 * df["bid_qty"] + rng.normal(scale=0.5, size=n)
    df[TARGET] = signal.astype(np.float32)
    return df


def main():
    df = make_frame()
    assert x_columns(df) == ["X1", "X2", "X3"]
    assert TARGET not in feature_columns(df)

    matrix = feature_matrix(df)
    assert matrix.flags.c_contiguous and matrix.dtype == np.float32
    assert np.array_equal(matrix, df[feature_columns(df)].to_numpy())

    fit, val = time_split(df)
    assert fit.index.max() < val.index.min(), "holdout must come after the fit period"
    assert val.index.min() - fit.index.max() > pd.Timedelta(hours=24), "embargo gap missing"
    assert len(val) == 1000

    assert pearson([1, 2, 3], [5, 5, 5]) == 0.0
    assert abs(pearson([1, 2, 3], [2, 4, 6]) - 1.0) < 1e-12

    from sklearn.preprocessing import StandardScaler

    stock, chunked = StandardScaler().fit(matrix), ChunkedStandardScaler(chunk_columns=3).fit(matrix)
    for attr in ("mean_", "var_", "scale_"):
        assert np.array_equal(getattr(stock, attr), getattr(chunked, attr)), attr
    assert np.array_equal(stock.transform(matrix), chunked.transform(matrix))

    feats = feature_columns(df)
    for name, make in BASELINES.items():
        model = make().fit(fit[feats], fit[TARGET])
        score = pearson(val[TARGET], model.predict(val[feats]))
        expected_min = 0.0 if name == "constant_mean" else 0.5
        assert score >= expected_min, f"{name}: Pearson {score:.3f} below {expected_min}"

    folds = time_folds(len(df), n_folds=3, embargo=100)
    assert [v.stop - v.start for _, v in folds] == [833, 833, 834] and folds[-1][1].stop == len(df)
    assert all(v.start - f.stop == 100 and f.start == 0 for f, v in folds), "each fold needs the embargo gap"
    cv = cv_pearson(BASELINES["ridge"], matrix, df[TARGET].to_numpy(), folds)
    assert len(cv) == 3 and min(cv) > 0.5, cv

    target = df[TARGET].to_numpy()
    by_trees = cv_pearson_by_trees(lambda: lightgbm(n_estimators=30), matrix, target, folds)
    assert by_trees.shape == (3, 30)
    assert np.allclose(by_trees[:, 9], cv_pearson(lambda: lightgbm(n_estimators=10), matrix, target, folds)), "column n - 1 must be the score with n trees"

    noise = np.random.default_rng(1).normal(size=len(df))
    stopped = EarlyStoppedLGBM(patience=5, embargo=100).fit(matrix, noise)
    assert stopped.n_trees_ < 50, "a target without signal must stop long before the tree limit"
    assert stopped.predict(matrix).shape == (len(df),)

    idx = pd.date_range("2023-03-01", periods=100, freq="min").delete([10, 11, 50])
    coverage, sizes = minute_grid(idx)
    assert coverage["missing"] == 3 and coverage["gaps"] == 2
    assert coverage["longest_gap"] == pd.Timedelta(minutes=3) and sizes[pd.Timedelta(minutes=2)] == 1

    pairs = redundant_pairs(df.assign(X1_copy=df["X1"] * 2), ["X1", "X2", "X3", "X1_copy"])
    assert pairs["|corr| > 0.99"] == 1, pairs.to_dict()

    shifted = df.copy()
    shifted["X2"] = shifted["X2"] + 5
    auc, importances, single = adversarial_validation(df, shifted, feats, n_sample=500)
    assert auc > 0.9 and single.index[0] == "X2"
    assert drift_auc(df, shifted, feats, n_sample=500).equals(single)

    table = cv_table({"base": [0.05, 0.04], "better": [0.09, 0.05], "risky": [0.30, 0.01]})
    assert best_candidate(table, "base") == "better", "a higher mean with a collapsed fold must be rejected"
    a, b = matrix[:, 0], matrix[:, 1]
    assert np.allclose(blend(a, 1000 * b, 0.5), blend(a, b, 0.5)), "the scale of a model must not change its share"
    assert abs(pearson(blend(a, b, 1.0), a) - 1.0) < 1e-9
    assert ridge(alpha=10.0)[-1].alpha == 10.0
    spiky = matrix.copy()
    spiky[0, 0] = 1e6
    assert np.abs(ridge(clip=3.0)[:-1].fit_transform(spiky)).max() <= 3.0

    dup = np.column_stack([matrix[:, 5], matrix[:, 6], matrix[:, 5] * 2 + 1])
    assert prune_correlated(dup, 0.95, priority=[0, 1, 2]).tolist() == [0, 1]
    assert prune_correlated(dup, 0.95, priority=[2, 1, 0]).tolist() == [1, 2], "priority decides which duplicate survives"
    assert prune_correlated(dup, 1.0, priority=[0, 1, 2]).tolist() == [0, 1, 2]

    with tempfile.TemporaryDirectory() as d:
        sub = write_submission(val.index[:3], [0.0, 1.0, 2.0], os.path.join(d, "sub.csv"))
        assert list(sub.columns) == ["ID", "prediction"]

        df.astype("float64").to_parquet(os.path.join(d, "train.parquet"))
        test_df = df.astype("float64").reset_index(drop=True)
        test_df[TARGET] = 0
        test_df.index = pd.RangeIndex(1, len(df) + 1, name="ID")
        test_df.to_parquet(os.path.join(d, "test.parquet"))

        train_back, test_back = load_train(d), load_test(d)
        assert train_back.equals(df) and train_back.index.equals(df.index)
        assert (test_back.dtypes == "float32").all() and test_back.index.equals(test_df.index)
        assert list(test_back.columns) == list(df.columns) and (test_back[TARGET] == 0).all()
    print("ok")


if __name__ == "__main__":
    main()
