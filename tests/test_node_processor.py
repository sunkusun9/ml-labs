import pytest
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder

from mllabs._data_wrapper import PandasWrapper, wrap
from mllabs._node_processor import PredictProcessor, TransformProcessor

try:
    import polars as pl
    NATIVES = [pd.DataFrame, pl.DataFrame]
except ImportError:
    NATIVES = [pd.DataFrame]


def make_wrapper(df_or_array, columns=None):
    if isinstance(df_or_array, pd.DataFrame):
        return PandasWrapper(df_or_array)
    arr = np.array(df_or_array)
    df = pd.DataFrame(arr, columns=columns)
    return PandasWrapper(df)


def make_data(X=None, y=None):
    """Build {key: DataWrapper} dict for fit/fit_process/process."""
    d = {}
    if X is not None:
        d['X'] = make_wrapper(X)
    if y is not None:
        d['y'] = make_wrapper(y)
    return d


@pytest.fixture
def x_data():
    train = pd.DataFrame({'a': [1.0, 2.0, 3.0, 4.0], 'b': [10.0, 20.0, 30.0, 40.0]})
    train_v = pd.DataFrame({'a': [1.5, 2.5], 'b': [15.0, 25.0]})
    valid = pd.DataFrame({'a': [5.0, 6.0], 'b': [50.0, 60.0]})
    return train, train_v, valid


@pytest.fixture
def y_data():
    train = pd.DataFrame({'label': ['Absence', 'Presence', 'Absence', 'Presence']})
    train_v = pd.DataFrame({'label': ['Absence', 'Presence']})
    valid = pd.DataFrame({'label': ['Presence', 'Absence']})
    return train, train_v, valid


class TestTransformProcessorWithX:
    def test_fit_sets_X_(self, x_data):
        train, train_v, valid = x_data
        proc = TransformProcessor('std', StandardScaler)
        proc.fit(make_data(X=train), make_data(X=train_v))
        assert proc.X_ == ['a', 'b']

    def test_fit_creates_obj(self, x_data):
        train, train_v, valid = x_data
        proc = TransformProcessor('std', StandardScaler)
        proc.fit(make_data(X=train), make_data(X=train_v))
        assert isinstance(proc.obj, StandardScaler)

    def test_fit_process_returns_wrapper(self, x_data):
        train, train_v, valid = x_data
        proc = TransformProcessor('std', StandardScaler)
        result = proc.fit_process(make_data(X=train), make_data(X=train_v))
        assert isinstance(result, PandasWrapper)
        assert result.get_columns() == ['std__a', 'std__b']
        assert len(result.to_array()) == 4

    def test_process_transforms_valid(self, x_data):
        train, train_v, valid = x_data
        proc = TransformProcessor('std', StandardScaler)
        proc.fit_process(make_data(X=train), make_data(X=train_v))
        result = proc.process(make_data(X=valid))
        assert isinstance(result, PandasWrapper)
        assert result.get_columns() == ['std__a', 'std__b']

    def test_fit_process_output_vars_from_get_feature_names_out(self, x_data):
        train, train_v, valid = x_data
        proc = TransformProcessor('ohe', OneHotEncoder, params={'sparse_output': False})
        proc.fit_process(make_data(X=train), make_data(X=train_v))
        assert proc.output_vars is not None
        assert all(col.startswith('ohe__') for col in proc.output_vars)


class TestTransformProcessorNoX:
    def test_fit_without_x_sets_empty_X_(self, y_data):
        train, train_v, valid = y_data
        proc = TransformProcessor('le', LabelEncoder)
        proc.fit(make_data(y=train), make_data(y=train_v))
        assert proc.X_ == []

    def test_fit_without_x_creates_obj(self, y_data):
        train, train_v, valid = y_data
        proc = TransformProcessor('le', LabelEncoder)
        proc.fit(make_data(y=train), make_data(y=train_v))
        assert isinstance(proc.obj, LabelEncoder)
        assert hasattr(proc.obj, 'classes_')

    def test_fit_without_x_encodes_correctly(self, y_data):
        train, train_v, valid = y_data
        proc = TransformProcessor('le', LabelEncoder)
        proc.fit(make_data(y=train), make_data(y=train_v))
        classes = list(proc.obj.classes_)
        assert 'Absence' in classes
        assert 'Presence' in classes

    def test_fit_without_x_sets_output_vars_to_y_columns(self, y_data):
        train, train_v, valid = y_data
        proc = TransformProcessor('le', LabelEncoder)
        proc.fit(make_data(y=train), make_data(y=train_v))
        assert proc.output_vars == ['label']

    def test_fit_process_without_x_returns_encoded(self, y_data):
        train, train_v, valid = y_data
        proc = TransformProcessor('le', LabelEncoder)
        result = proc.fit_process(make_data(y=train), make_data(y=train_v))
        assert isinstance(result, PandasWrapper)
        assert result.get_columns() == ['label']
        arr = result.to_array().ravel()
        assert set(arr).issubset({0, 1})

    def test_fit_process_without_x_presence_is_1(self, y_data):
        train, train_v, valid = y_data
        proc = TransformProcessor('le', LabelEncoder)
        proc.fit_process(make_data(y=train), make_data(y=train_v))
        presence_encoded = proc.obj.transform(['Presence'])[0]
        assert presence_encoded == 1

    def test_process_without_x_transforms_valid(self, y_data):
        train, train_v, valid = y_data
        proc = TransformProcessor('le', LabelEncoder)
        proc.fit_process(make_data(y=train), make_data(y=train_v))
        result = proc.process(make_data(y=valid))
        assert isinstance(result, PandasWrapper)
        arr = result.to_array().ravel()
        assert set(arr).issubset({0, 1})

    def test_process_without_x_correct_encoding(self, y_data):
        train, train_v, valid = y_data
        proc = TransformProcessor('le', LabelEncoder)
        proc.fit_process(make_data(y=train), make_data(y=train_v))
        # valid has ['Presence', 'Absence']
        result = proc.process(make_data(y=valid))
        arr = result.to_array().ravel()
        absence_val = proc.obj.transform(['Absence'])[0]
        presence_val = proc.obj.transform(['Presence'])[0]
        assert arr[0] == presence_val
        assert arr[1] == absence_val


class TestPredictProcessorPolarsY:
    @pytest.fixture
    def polars_data(self):
        pl = pytest.importorskip('polars')
        from mllabs._data_wrapper import PolarsWrapper
        X = pl.DataFrame({'a': [0.0, 0.1, 5.0, 5.1], 'b': [0.0, 0.2, 5.0, 5.2]})
        y = pl.Series('target', [0, 0, 1, 1])
        return {'X': PolarsWrapper(X), 'y': PolarsWrapper(y)}

    def test_fit_process_output_name(self, polars_data):
        from sklearn.cluster import KMeans
        from mllabs._node_processor import PredictProcessor
        proc = PredictProcessor('km', KMeans, method='fit_predict',
                                params={'n_clusters': 2, 'n_init': 1, 'random_state': 0})
        proc.fit_process(polars_data)
        assert proc.output_vars == ['km__target']

    def test_fit_output_name(self, polars_data):
        from sklearn.cluster import KMeans
        from mllabs._node_processor import PredictProcessor
        proc = PredictProcessor('km', KMeans, method='predict',
                                params={'n_clusters': 2, 'n_init': 1, 'random_state': 0})
        proc.fit(polars_data)
        assert proc.output_vars == ['km__target']


class TestPredictProcessorIntYName:
    def _fit_process(self, X, y):
        from sklearn.cluster import KMeans
        from mllabs._node_processor import PredictProcessor
        proc = PredictProcessor('km', KMeans, method='fit_predict',
                                params={'n_clusters': 2, 'n_init': 1, 'random_state': 0})
        proc.fit_process({'X': X, 'y': y})
        return proc

    def test_unnamed_pandas_series_y(self):
        X = PandasWrapper(pd.DataFrame({'a': [0.0, 0.1, 5.0, 5.1]}))
        y = PandasWrapper(pd.Series([0, 0, 1, 1]))
        assert self._fit_process(X, y).output_vars == ['km__0']

    def test_numpy_y(self):
        from mllabs._data_wrapper import NumpyWrapper
        X = NumpyWrapper(np.array([[0.0], [0.1], [5.0], [5.1]]))
        y = NumpyWrapper(np.array([0, 0, 1, 1]))
        assert self._fit_process(X, y).output_vars == ['km__0']


class TestOutputShapes:
    X = pd.DataFrame({'a': np.arange(12.)})

    @pytest.mark.parametrize('native', NATIVES)
    @pytest.mark.parametrize('n', [1, 3])
    def test_xless_process(self, native, n):
        from sklearn.preprocessing import LabelEncoder
        p = TransformProcessor('n', LabelEncoder)
        p.fit_process({'y': wrap(native({'t': ['a', 'b', 'a']}))})
        out = p.process({'y': wrap(native({'t': ['a', 'b', 'a'][:n]}))}).data
        assert out['t'].to_list() == [0, 1, 0][:n]

    def test_fit_predict_scores_new_data(self):
        from sklearn.cluster import KMeans
        p = PredictProcessor('n', KMeans, method='fit_predict', params={'n_clusters': 2, 'random_state': 0})
        fitted = p.fit_process({'X': wrap(self.X)}).data
        pd.testing.assert_frame_equal(p.process({'X': wrap(self.X)}).data, fitted)

    def test_unusable_method_is_refused_before_training(self):
        from sklearn.cluster import DBSCAN
        from sklearn.linear_model import LogisticRegression
        with pytest.raises(ValueError, match='decision_function'):
            PredictProcessor('n', LogisticRegression, method='decision_function')
        with pytest.raises(ValueError, match='DBSCAN'):
            PredictProcessor('n', DBSCAN, method='fit_predict')

    @pytest.mark.parametrize('native', NATIVES)
    def test_several_targets(self, native):
        from sklearn.linear_model import LinearRegression
        p = PredictProcessor('n', LinearRegression)
        p.fit({'X': wrap(native({'a': np.arange(12.)})),
               'y': wrap(native({'t': np.arange(12.), 'u': np.arange(12.) * 2}))})
        out = p.process({'X': wrap(native({'a': np.arange(12.)}))})
        assert list(out.get_columns()) == ['n__t', 'n__u'] == p.output_vars

    def test_several_targets_predict_proba(self):
        from sklearn.tree import DecisionTreeClassifier
        p = PredictProcessor('n', DecisionTreeClassifier, method='predict_proba')
        p.fit({'X': wrap(self.X), 'y': wrap(pd.DataFrame({'t': [0, 1] * 6, 'u': [0, 1, 2] * 4}))})
        out = p.process({'X': wrap(self.X)}).data
        assert list(out.columns) == ['n__t_0', 'n__t_1', 'n__u_0', 'n__u_1', 'n__u_2']
        assert (out.sum(axis=1) == 2).all()

    @pytest.mark.parametrize('native', NATIVES)
    def test_the_input_keeps_its_column_names(self, native):
        from sklearn.preprocessing import FunctionTransformer
        data = native({'a': [1., 2.]})
        out = TransformProcessor('n', FunctionTransformer).fit_process({'X': wrap(data)})
        assert list(out.get_columns()) == ['n__a']
        assert list(data.columns) == ['a']
