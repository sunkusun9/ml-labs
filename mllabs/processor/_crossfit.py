import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone, is_regressor
from sklearn.model_selection import check_cv

from .._data_wrapper import DataWrapper


def _take(arr, indices):
    if arr is None:
        return None
    if hasattr(arr, 'iloc'):
        return arr.iloc[indices]
    return arr[indices]


def _is_regressor(estimator):
    try:
        return is_regressor(estimator)
    except AttributeError:
        return False


class CrossFitTransformer(BaseEstimator, TransformerMixin):

    def __init__(self, estimator, cv=5, method='predict_proba', stratified=True):
        self.estimator = estimator
        self.cv = cv
        self.method = method
        self.stratified = stratified

    def _make_cv(self, y):
        if not isinstance(self.cv, int):
            return self.cv
        stratified = self.stratified and y is not None and not _is_regressor(self.estimator)
        return check_cv(self.cv, None if y is None else np.asarray(y), classifier=stratified)

    def _predict(self, estimator, X):
        pred = np.asarray(getattr(estimator, self.method)(X))
        if pred.dtype == object:
            pred = np.array(pred.tolist())
        if pred.ndim == 1:
            return pred.reshape(-1, 1)
        return pred

    def _predict_fold(self, estimator, X):
        pred = self._predict(estimator, X)
        classes = getattr(estimator, 'classes_', None)
        if self.method == 'predict' or classes is None or np.array_equal(classes, self.classes_):
            return pred
        if self.method != 'predict_proba' or pred.shape[1] != len(classes):
            missing = [c for c in self.classes_ if c not in classes]
            raise ValueError(
                f"A fold was trained without class(es) {missing}, so its "
                f"{self.method} output has no value for them. Use a cv that keeps "
                f"every class in every training fold")
        position = {c: i for i, c in enumerate(self.classes_)}
        aligned = np.zeros((len(pred), self.n_outputs_), dtype=pred.dtype)
        aligned[:, [position[c] for c in classes]] = pred
        return aligned

    def _to_input_type(self, pred, X):
        wrapper = DataWrapper.from_native(X)
        names = self.get_feature_names_out()
        index = wrapper.get_index()
        return type(wrapper).from_output(pred, names, index).to_native()

    @staticmethod
    def _fit_one(estimator, X, y, sample_weight):
        if sample_weight is None:
            return estimator.fit(X, y)
        return estimator.fit(X, y, sample_weight=sample_weight)

    def fit(self, X, y=None, sample_weight=None):
        self.estimator_ = clone(self.estimator)
        self._fit_one(self.estimator_, X, y, sample_weight)
        self.n_outputs_ = self._predict(self.estimator_, _take(X, slice(0, 2))).shape[1]
        if hasattr(self.estimator_, 'classes_'):
            self.classes_ = self.estimator_.classes_
        return self

    def fit_transform(self, X, y=None, sample_weight=None):
        self.fit(X, y, sample_weight=sample_weight)

        preds, rows = [], []
        for train_idx, val_idx in self._make_cv(y).split(X, y):
            est = clone(self.estimator)
            self._fit_one(est, _take(X, train_idx), _take(y, train_idx), _take(sample_weight, train_idx))
            preds.append(self._predict_fold(est, _take(X, val_idx)))
            rows.append(val_idx)

        rows = np.concatenate(rows)
        order = np.argsort(rows)
        if not np.array_equal(rows[order], np.arange(len(X))):
            raise ValueError(
                f"cv={self.cv!r} is not a partition: every row must be in exactly one "
                f"validation fold to get an out-of-fold prediction")
        return self._to_input_type(np.concatenate(preds)[order], X)

    def transform(self, X):
        return self._to_input_type(self._predict(self.estimator_, X), X)

    def get_feature_names_out(self, input_features=None):
        prefix = type(self.estimator).__name__.lower()
        if self.method == 'predict':
            if self.n_outputs_ == 1:
                return [f'{prefix}_pred']
            return [f'{prefix}_pred_{i}' for i in range(self.n_outputs_)]
        if len(getattr(self, 'classes_', ())) == self.n_outputs_:
            return [f'{prefix}_{c}' for c in self.classes_]
        return [f'{prefix}_{i}' for i in range(self.n_outputs_)]

    def set_output(self, transform=None):
        pass
