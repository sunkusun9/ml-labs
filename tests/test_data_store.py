import numpy as np
import pandas as pd
import pytest

from mllabs import DataStore


@pytest.fixture
def store(tmp_path):
    return DataStore(tmp_path / 'data')


@pytest.fixture
def df():
    return pd.DataFrame({'a': [1, 2, 3], 'b': [1.0, np.nan, 3.0], 'c': ['x', 'y', 'z']})


def _since(store, name, version=None):
    return {c['col']: c['since'] for c in store.columns(name, version)}


class TestNames:

    @pytest.mark.parametrize('name', ['train', 't2', 'raw_v2'])
    def test_valid(self, store, df, name):
        assert store.set(name, df) == 1

    @pytest.mark.parametrize('name', ['Train', '2t', '_t', 'a-b', 'a:b', 'a b', '', None])
    def test_invalid(self, store, df, name):
        with pytest.raises(ValueError):
            store.set(name, df)


class TestSet:

    def test_first_version_is_one(self, store, df):
        assert store.set('train', df, note='prep') == 1
        assert store.latest('train') == 1
        v = store.versions('train')[0]
        assert (v['version'], v['note'], v['n_rows'], v['rows_since']) == (1, 'prep', 3, 1)
        assert v['created_at'] is not None

    def test_identical_data_reuses_latest(self, store, df):
        store.set('train', df)
        assert store.set('train', df.copy()) == 1
        assert [v['version'] for v in store.versions('train')] == [1]

    def test_get_returns_what_was_set(self, store, df):
        store.set('train', df)
        pd.testing.assert_frame_equal(store.get('train'), df)
        pd.testing.assert_frame_equal(store.get('train', 1), df)

    def test_columns_record_dtype_and_order(self, store, df):
        store.set('train', df)
        assert store.columns('train') == [
            {'col': 'a', 'dtype': 'int64', 'since': 1},
            {'col': 'b', 'dtype': 'float64', 'since': 1},
            {'col': 'c', 'dtype': str(df['c'].dtype), 'since': 1},
        ]

    def test_names_and_contains(self, store, df):
        store.set('train', df)
        store.set('test', df)
        assert store.names() == ['test', 'train']
        assert 'train' in store
        assert 'nope' not in store


class TestSince:

    def test_value_change_bumps_only_that_column(self, store, df):
        store.set('train', df)
        new = df.copy()
        new.loc[0, 'b'] = 9.0
        assert store.set('train', new) == 2
        assert _since(store, 'train') == {'a': 1, 'b': 2, 'c': 1}
        assert store.versions('train')[-1]['rows_since'] == 1

    def test_added_column_gets_new_version(self, store, df):
        store.set('train', df)
        store.set('train', df.assign(d=0))
        assert _since(store, 'train') == {'a': 1, 'b': 1, 'c': 1, 'd': 2}

    def test_since_is_inherited_across_versions(self, store, df):
        store.set('train', df)
        v2 = df.assign(b=[0.0, 0.0, 0.0])
        store.set('train', v2)
        store.set('train', v2.assign(d=1))
        assert _since(store, 'train', 3) == {'a': 1, 'b': 2, 'c': 1, 'd': 3}

    def test_row_change_bumps_everything(self, store, df):
        store.set('train', df)
        store.set('train', df.iloc[::-1])
        assert _since(store, 'train') == {'a': 2, 'b': 2, 'c': 2}
        assert store.versions('train')[-1]['rows_since'] == 2

    def test_restored_values_read_as_changed(self, store, df):
        store.set('train', df)
        store.set('train', df.assign(a=[0, 0, 0]))
        store.set('train', df)
        assert _since(store, 'train', 3)['a'] == 3


class TestDiff:

    def test_skips_versions_without_loading(self, store, df):
        store.set('train', df)
        store.set('train', df.assign(a=[0, 0, 0]))
        store.set('train', df.assign(a=[0, 0, 0]).drop(columns=['c']).assign(d=1))
        d = store.diff('train', 1, 3)
        assert d == {'rows_changed': False, 'added': ['d'], 'removed': ['c'], 'changed': ['a']}

    def test_rows(self, store, df):
        store.set('train', df)
        store.set('train', df.iloc[:2])
        d = store.diff('train', 1, 2)
        assert d['rows_changed']
        assert d['changed'] == ['a', 'b', 'c']

    def test_same_version(self, store, df):
        store.set('train', df)
        assert store.diff('train', 1, 1) == {
            'rows_changed': False, 'added': [], 'removed': [], 'changed': []}


class TestMissing:

    def test_get_unknown_name(self, store):
        with pytest.raises(KeyError):
            store.get('train')

    def test_get_unknown_version(self, store, df):
        store.set('train', df)
        with pytest.raises(KeyError):
            store.get('train', 5)

    def test_columns_unknown_version(self, store, df):
        store.set('train', df)
        with pytest.raises(KeyError):
            store.columns('train', 5)

    def test_latest_unknown(self, store):
        assert store.latest('train') is None


class TestRemoveVersion:

    def test_removes_old_version(self, store, df):
        store.set('train', df)
        store.set('train', df.assign(a=[0, 0, 0]))
        store.remove_version('train', 1)
        assert [v['version'] for v in store.versions('train')] == [2]
        with pytest.raises(KeyError):
            store.get('train', 1)

    def test_refuses_latest(self, store, df):
        store.set('train', df)
        with pytest.raises(ValueError):
            store.remove_version('train', 1)

    def test_unknown_version(self, store, df):
        store.set('train', df)
        with pytest.raises(KeyError):
            store.remove_version('train', 7)

    def test_numbers_are_not_reused(self, store, df):
        store.set('train', df)
        store.set('train', df.assign(a=[0, 0, 0]))
        store.remove_version('train', 1)
        assert store.set('train', df) == 3


class TestSharing:

    def test_held_version_is_shared(self, store, df):
        store.set('train', df)
        assert store.get('train', 1) is store.get('train', 1)

    def test_released_when_nobody_holds_it(self, store, df):
        import gc
        store.set('train', df)
        store.get('train', 1)
        gc.collect()
        assert ('train', 1) not in store._loaded

    def test_numpy_is_shared(self, store):
        store.set('arr', np.zeros((2, 2)))
        assert store.get('arr') is store.get('arr')

    def test_polars_is_shared(self, store):
        pl = pytest.importorskip('polars')
        store.set('p', pl.DataFrame({'a': [1, 2]}))
        assert store.get('p') is store.get('p')


class TestPersistence:

    def test_reopen(self, tmp_path, df):
        DataStore(tmp_path / 'data').set('train', df)
        store = DataStore(tmp_path / 'data')
        assert store.latest('train') == 1
        assert store.set('train', df) == 1


class TestOtherLibraries:

    def test_numpy(self, store):
        arr = np.array([[1.0, 2.0], [3.0, 4.0]])
        store.set('arr', arr)
        new = arr.copy()
        new[0, 1] = 5.0
        assert store.set('arr', new) == 2
        assert _since(store, 'arr') == {'0': 1, '1': 2}

    def test_polars(self, store):
        pl = pytest.importorskip('polars')
        df = pl.DataFrame({'a': [1, 2], 'b': [1.0, None]})
        store.set('p', df)
        assert store.set('p', df.clone()) == 1
        assert store.set('p', df.with_columns(pl.col('a') * 2)) == 2
        assert _since(store, 'p') == {'a': 2, 'b': 1}


class TestDescribe:

    def test_nothing_described(self, store, df):
        store.set('train', df)
        assert store.description('train') == '' and store.column_descriptions('train') == {}

    def test_only_what_is_given_changes(self, store, df):
        store.set('train', df)
        store.describe('train', 'One row per patient', columns={'c': 'site', 'a': ' age \n'})
        store.describe('train', columns={'b': 'weight'})
        assert store.description('train') == 'One row per patient'
        assert list(store.column_descriptions('train').items()) == [
            ('a', 'age'), ('b', 'weight'), ('c', 'site')]
        store.describe('train', 'Patients')
        store.describe('train', columns={'a': ''})
        assert store.description('train') == 'Patients'
        assert store.column_descriptions('train') == {'b': 'weight', 'c': 'site'}
        store.describe('train', '')
        assert store.description('train') == ''

    def test_belongs_to_the_name_not_to_a_version(self, store, df):
        store.set('train', df)
        store.describe('train', 'kept', columns={'a': 'age', 'c': 'site'})
        assert store.latest('train') == 1 and store.set('train', df) == 1
        store.set('train', df.drop(columns='c'))
        assert store.description('train') == 'kept'
        assert store.column_descriptions('train') == {'a': 'age'}
        assert store.column_descriptions('train', 1) == {'a': 'age', 'c': 'site'}
        store.describe('train', columns={'c': 'clinic'})
        assert store.column_descriptions('train', 1)['c'] == 'clinic'

    def test_a_refused_call_writes_nothing(self, store, df):
        store.set('train', df)
        with pytest.raises(ValueError, match="'z'"):
            store.describe('train', 'x', columns={'a': 'age', 'z': 'typo'})
        with pytest.raises(TypeError):
            store.describe('train', 'x', columns={'a': 3})
        with pytest.raises(TypeError):
            store.describe('train', 3)
        assert store.description('train') == '' and store.column_descriptions('train') == {}
        for call in (lambda: store.describe('no', 'x'), lambda: store.description('no'),
                     lambda: store.column_descriptions('no')):
            with pytest.raises(KeyError):
                call()

    def test_numpy_columns_are_named_by_offset(self, store):
        store.set('arr', np.zeros((2, 2)))
        store.describe('arr', columns={1: 'second'})
        assert store.column_descriptions('arr') == {'1': 'second'}

    def test_a_store_written_before(self, store, df):
        import sqlite3
        store.set('train', df)
        conn = sqlite3.connect(store.db_path)
        conn.execute('DROP TABLE dataset_descriptions')
        conn.execute('DROP TABLE column_descriptions')
        conn.commit()
        conn.close()
        again = DataStore(store.path)
        again.describe('train', 'now')
        assert again.description('train') == 'now'
