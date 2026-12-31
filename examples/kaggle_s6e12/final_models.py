import os

import numpy as np
import polars as pl
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH', 'true')


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def _proba(p):
    return np.stack([1 - p, p], axis = 1)


def _node(col):
    return col.split('__')[0] if '__' in col else None


class LinearStartBoosting(ClassifierMixin, BaseEstimator):
    def __init__(self, library, linear_nodes, tree_nodes, params, n_rounds, seeds = (1, 2)):
        self.library = library
        self.linear_nodes = linear_nodes
        self.tree_nodes = tree_nodes
        self.params = params
        self.n_rounds = n_rounds
        self.seeds = seeds

    def _linear(self, X):
        return X.select(self.linear_cols_).to_numpy().astype(np.float64)

    def _trees(self, X):
        codes = [
            pl.col(c).cast(pl.String).replace_strict(levels, default = None, return_dtype = pl.Float32)
            for c, levels in self.levels_.items()
        ]
        return X.select(self.tree_cols_).with_columns(codes).to_numpy().astype(np.float32)

    def _dmatrix(self, X, margin, y = None):
        import xgboost as xgb
        types = ['c' if c in self.levels_ else 'q' for c in self.tree_cols_]
        cls = xgb.DMatrix if y is None else xgb.QuantileDMatrix
        return cls(X, y, base_margin = margin, feature_types = types, enable_categorical = True)

    def fit(self, X, y):
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        self.linear_cols_ = [c for c in X.columns if _node(c) in self.linear_nodes]
        self.tree_cols_ = [c for c in X.columns if _node(c) is None or _node(c) in self.tree_nodes]
        self.levels_ = {
            c: {v: i for i, v in enumerate(sorted(X[c].cast(pl.String).unique().to_list()))}
            for c in self.tree_cols_ if not X.schema[c].is_numeric() and X.schema[c] != pl.Boolean
        }
        X_linear = self._linear(X)
        self.linear_ = LogisticRegression(solver = 'newton-cholesky', tol = 1e-6).fit(X_linear, y)
        margin = self.linear_.decision_function(X_linear)
        X_tree = self._trees(X)
        if self.library == 'lightgbm':
            import lightgbm as lgb
            cat_idx = [self.tree_cols_.index(c) for c in self.levels_]
            self.boosters_ = [
                lgb.train(
                    {**self.params, 'objective': 'binary', 'seed': s, 'verbose': -1},
                    lgb.Dataset(X_tree, y, init_score = margin, categorical_feature = cat_idx), self.n_rounds
                ) for s in self.seeds
            ]
        else:
            import xgboost as xgb
            data = self._dmatrix(X_tree, margin, y)
            self.boosters_ = [
                xgb.train({**self.params, 'objective': 'binary:logistic', 'seed': s}, data, self.n_rounds)
                for s in self.seeds
            ]
        return self

    def predict_proba(self, X):
        margin = self.linear_.decision_function(self._linear(X))
        X_tree = self._trees(X)
        if self.library == 'lightgbm':
            preds = [_sigmoid(margin + b.predict(X_tree, raw_score = True)) for b in self.boosters_]
        else:
            data = self._dmatrix(X_tree, margin)
            preds = [b.predict(data).astype(np.float64) for b in self.boosters_]
        return _proba(np.mean(preds, axis = 0))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis = 1)]


def _shared_embedding_head():
    import tensorflow as tf
    from mllabs.nn._head import NNHead

    class SharedEmbeddingHead(NNHead):
        def __init__(self, input_model, sizes = (), dim = 5):
            super().__init__(input_model)
            self.n_cols = len(sizes)
            self.dim = dim
            self.offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32)
            self.embedding = tf.keras.layers.Embedding(int(np.sum(sizes)), dim)

        def call(self, inputs):
            x = self.input_model(inputs)['__cont__']
            codes = tf.cast(tf.round(x[:, -self.n_cols:]), tf.int32) + self.offsets
            return tf.concat([x[:, :-self.n_cols], tf.reshape(self.embedding(codes), [-1, self.n_cols * self.dim])], axis = 1)

    return SharedEmbeddingHead


def __getattr__(name):
    if name == 'SharedEmbeddingHead':
        cls = _shared_embedding_head()
        cls.__qualname__ = name
        globals()[name] = cls
        return cls
    raise AttributeError(name)


class ValueEmbeddingNN(ClassifierMixin, BaseEstimator):
    def __init__(
        self, embed_nodes, embed_cols, units = (512, 256, 128), dropout = 0.05, embedding_dim = 5,
        epochs = 3, batch_size = 256, learning_rate = 1e-3, seeds = (1, 2, 3, 4)
    ):
        self.embed_nodes = embed_nodes
        self.embed_cols = embed_cols
        self.units = units
        self.dropout = dropout
        self.embedding_dim = embedding_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.seeds = seeds

    def _values(self, X, col):
        return X[col].cast(pl.String).to_numpy().astype(str) if col in self.embed_cols else X[col].to_numpy()

    def _codes(self, X, col):
        levels, values = self.levels_[col], self._values(X, col)
        idx = np.searchsorted(levels, values).clip(0, len(levels) - 1)
        return np.where(levels[idx] == values, idx, len(levels))

    def _inputs(self, X):
        x_cont = self.scaler_.transform(X.select(self.cont_cols_).to_numpy().astype(np.float64)).clip(-4, 4)
        x_code = np.stack([self._codes(X, c) for c in self.levels_], axis = 1)
        return np.concatenate([x_cont, x_code], axis = 1).astype(np.float32)

    def fit(self, X, y):
        import sys
        import tensorflow as tf
        from mllabs.nn import NNClassifier
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        coded = [c for c in X.columns if c in self.embed_cols or _node(c) in self.embed_nodes]
        self.cont_cols_ = [c for c in X.columns if c not in coded]
        self.levels_ = {c: np.unique(self._values(X, c)) for c in coded}
        self.scaler_ = StandardScaler().fit(X.select(self.cont_cols_).to_numpy().astype(np.float64))
        inputs = self._inputs(X)
        steps = int(np.ceil(len(y) / self.batch_size)) * self.epochs
        self.models_ = []
        for s in self.seeds:
            model = NNClassifier(
                cat_cols = [], head = sys.modules[__name__].SharedEmbeddingHead,
                head_params = {'sizes': [len(v) + 1 for v in self.levels_.values()], 'dim': self.embedding_dim},
                hidden = {'units': list(self.units), 'dropout': self.dropout, 'activation': 'silu'},
                epochs = self.epochs, batch_size = self.batch_size, early_stopping = None, validation_fraction = 0,
                learning_rate = tf.keras.optimizers.schedules.CosineDecay(self.learning_rate, steps), random_state = s
            ).fit(inputs, y)
            model.learning_rate = self.learning_rate
            model.batch_size = 8192
            self.models_.append(model)
        return self

    def predict_proba(self, X):
        inputs = self._inputs(X)
        return _proba(np.mean([m.predict_proba(inputs)[:, 1] for m in self.models_], axis = 0).astype(np.float64))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis = 1)]
