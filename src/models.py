"""Models and cross-validation loops used by the notebooks.

Every model is a scikit-learn style estimator (fit / predict), so the notebooks train
and score all of them with the same loops.
"""
import numpy as np
from lightgbm import LGBMRegressor, early_stopping
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.utils.validation import check_array

from src.data import EMBARGO_ROWS
from src.utils import pearson


class ChunkedStandardScaler(StandardScaler):
    """StandardScaler fitted on column chunks.

    The stock fit builds float64 temporaries the size of the whole matrix (about 12 GB for
    this data), which a free Colab runtime cannot hold. Column statistics are independent,
    so fitting chunk by chunk yields identical mean_, var_ and scale_.
    """

    def __init__(self, chunk_columns=100, copy=True):
        super().__init__(copy=copy)
        self.chunk_columns = chunk_columns

    def fit(self, X, y=None, sample_weight=None):
        X = check_array(X, dtype=[np.float64, np.float32])
        parts = [StandardScaler().fit(X[:, i : i + self.chunk_columns]) for i in range(0, X.shape[1], self.chunk_columns)]
        self.mean_ = np.concatenate([p.mean_ for p in parts])
        self.var_ = np.concatenate([p.var_ for p in parts])
        self.scale_ = np.concatenate([p.scale_ for p in parts])
        self.n_samples_seen_ = parts[0].n_samples_seen_
        self.n_features_in_ = X.shape[1]
        return self


def ridge(alpha: float = 1.0, clip: float | None = None):
    """Standardized features, ridge regression with L2 penalty `alpha`, solved by Cholesky in float64.

    With `clip`, standardized values are limited to +-clip standard deviations before the fit.

    In float32 the Gram matrix of these highly collinear columns is not numerically positive
    definite, and scikit-learn then silently falls back to a full SVD that takes minutes and
    over 10 GB. The float64 cast is a private copy, so the scaler and ridge work on it in place.
    """
    steps = [FunctionTransformer(np.asarray, kw_args={"dtype": np.float64}), ChunkedStandardScaler(copy=False)]
    if clip is not None:
        steps.append(FunctionTransformer(np.clip, kw_args={"a_min": -clip, "a_max": clip}))
    return make_pipeline(*steps, Ridge(alpha=alpha, solver="cholesky", copy_X=False))


LGBM_PARAMS = dict(
    n_estimators=500,
    learning_rate=0.03,
    num_leaves=31,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.5,
    random_state=0,
    verbose=-1,
)


def lightgbm(**overrides):
    """The Assignment 1 LightGBM baseline, with any parameter replaced by `overrides`."""
    return LGBMRegressor(**{**LGBM_PARAMS, **overrides})


class EarlyStoppedLGBM:
    """LightGBM that stops adding trees once its error on the latest fit rows stops improving.

    The last `tail_fraction` of the rows passed to fit is set aside, with the usual embargo
    before it, and only scored. Training stops when the squared error on that tail has not
    improved for `patience` trees, and predictions use the best tree count found.
    """

    def __init__(self, patience=50, tail_fraction=0.15, embargo=EMBARGO_ROWS, **overrides):
        self.patience, self.tail_fraction, self.embargo, self.overrides = patience, tail_fraction, embargo, overrides

    def fit(self, X, y):
        n_tail = int(len(X) * self.tail_fraction)
        head, tail = slice(0, len(X) - n_tail - self.embargo), slice(len(X) - n_tail, len(X))
        self.model_ = lightgbm(**self.overrides).fit(
            X[head], y[head], eval_set=[(X[tail], y[tail])], callbacks=[early_stopping(self.patience, verbose=False)],
        )
        self.n_trees_ = self.model_.best_iteration_
        return self

    def predict(self, X):
        return self.model_.predict(X)


BASELINES = {
    # Predicts the training mean. Pearson is undefined for a constant prediction,
    # so this is the "zero information" reference point.
    "constant_mean": lambda: DummyRegressor(strategy="mean"),
    "ridge": ridge,
    "lightgbm": lightgbm,
}


def cv_predict(make_model, X, y, folds) -> list[np.ndarray]:
    """Predictions of a freshly built model for the validation block of each (fit, validation) fold."""
    return [make_model().fit(X[fit], y[fit]).predict(X[val]) for fit, val in folds]


def fold_pearson(y, folds, predictions) -> list[float]:
    """Pearson correlation of each fold's validation predictions with the true values."""
    return [pearson(y[val], p) for (_, val), p in zip(folds, predictions)]


def cv_pearson(make_model, X, y, folds) -> list[float]:
    """Pearson correlation of a freshly built model on each (fit, validation) fold."""
    return fold_pearson(y, folds, cv_predict(make_model, X, y, folds))


def cv_pearson_by_trees(make_model, X, y, folds) -> np.ndarray:
    """Validation Pearson of a LightGBM model after each added tree: one row per fold, one column per tree count.

    The validation block is scored after every tree but never influences the fit, so column
    n - 1 equals cv_pearson for the same model limited to n trees, at the cost of one fit per fold.
    """
    def pearson_metric(y_true, y_pred):
        return "pearson", pearson(y_true, y_pred), True

    return np.array([
        make_model().fit(X[fit], y[fit], eval_set=[(X[val], y[val])], eval_metric=pearson_metric).evals_result_["valid_0"]["pearson"]
        for fit, val in folds
    ])
