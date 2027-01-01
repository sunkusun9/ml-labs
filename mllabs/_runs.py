from pathlib import Path
from tempfile import TemporaryDirectory

from ._common import check_name
from ._directory_store import ExperimenterStore, TrainerStore
from ._experimenter import Experimenter
from ._lock import removing
from ._records import ExperimenterRecords, TrainerRecords
from ._trainer import Trainer


class Runs:

    KIND = None
    TABLE = None
    FOLDER = None
    STORE = None
    CLASS = None

    def __init__(self, project):
        self.project = project
        self.held = {}

    def names(self):
        return self.project.store.names(self.TABLE)

    def stored(self):
        """``(name, path)`` of those whose directory is still there."""
        found = ((name, self.path(name)) for name in self.names())
        return [(name, path) for name, path in found if self.STORE.stored_at(path)]

    def present(self):
        return [name for name, _ in self.stored()]

    def missing(self):
        present = self.present()
        return [name for name in self.names() if name not in present]

    def path(self, name):
        return self.project.path / self.FOLDER / name

    def records(self, name):
        raise NotImplementedError

    def _load(self, name):
        raise NotImplementedError

    def _shared(self):
        return {'cache': self.project.cache, 'code': self.project.code}

    def _forget(self, name):
        pass

    def all(self):
        names = self.present()
        for name in set(self.held) - set(names):
            del self.held[name]
        for name in names:
            if name not in self.held:
                self.held[name] = self._load(name)
        return self.held

    def current(self, name):
        if name not in self.names():
            raise KeyError(name)
        run = self.held.get(name)
        if run is None:
            run = self.held[name] = self._load(name)
        return run if run._is_current() else self._load(name)

    def set(self, name, data, data_version, pipeline_version, exist, options):
        managed = name in self.names()
        if not managed:
            check_name(name, self.KIND)
        if managed or self.STORE.stored_at(self.path(name)):
            if exist == 'skip' and managed:
                return self.all().get(name) or self._load(name)
            self._require_replace(name, managed, exist)
        pipeline = self.project.load_pipeline(pipeline_version)
        path = self.path(name)
        path.parent.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix='.new-', dir=path.parent) as tmp:
            made = Path(tmp) / 'run'
            run = self.CLASS(made, name, self.project.datasets, data,
                             data_version=data_version, **self._shared(), **options)
            run.set_pipeline(pipeline)
            if managed:
                self.remove(name)
            elif self.STORE.stored_at(path):
                with removing(path, f'{self.KIND} {name!r}'):
                    pass
            if path.is_dir():
                path.rmdir()
            made.rename(path)
        self.project.store.register(self.TABLE, name)
        self.held[name] = self._load(name)
        return self.held[name]

    def _require_replace(self, name, managed, exist):
        # Two different questions. The index says what this project manages;
        # the directory says whether the spot is physically taken — by something
        # built outside this project, say. Either is a refusal, but they are not
        # the same fact and should not read as if they were.
        if exist not in ('error', 'skip', 'replace'):
            raise ValueError(f'Unknown exist mode: {exist!r}')
        if exist == 'replace':
            return
        if managed:
            raise ValueError(
                f'{self.KIND} {name!r} already exists in this project. Reach for it '
                f'through project.{self.TABLE}[{name!r}], or remove it first.'
            )
        advice = ("Remove it first, or use exist='replace'." if exist == 'skip'
                  else 'Constructing over it would restart it.')
        raise ValueError(
            f'{self.KIND} {name!r} is not in this project, but {self.path(name)} already '
            f'holds one. {advice}'
        )

    def remove(self, name):
        if name not in self.names():
            raise KeyError(f'No {self.KIND} named {name!r} in this project')
        with removing(self.path(name), f'{self.KIND} {name!r}'):
            self.project.store.remove(self.TABLE, name)
            self._forget(name)
        self.held.pop(name, None)


class Experimenters(Runs):

    KIND = 'Experimenter'
    TABLE = 'experimenters'
    FOLDER = 'exp'
    STORE = ExperimenterStore
    CLASS = Experimenter

    def records(self, name):
        if name not in self.names():
            raise KeyError(name)
        return ExperimenterRecords(self.path(name), self.project.trials, self.project.datasets)

    def _shared(self):
        return {**super()._shared(), 'trial_store': self.project.trials}

    def _load(self, name):
        return Experimenter.load_experimenter(self.path(name), self.project.datasets,
                                              **self._shared())

    def _forget(self, name):
        self.project.trials.remove_hist(experimenter=name)


class Trainers(Runs):

    KIND = 'Trainer'
    TABLE = 'trainers'
    FOLDER = 'trainers'
    STORE = TrainerStore
    CLASS = Trainer

    def records(self, name):
        if name not in self.names():
            raise KeyError(name)
        return TrainerRecords(self.path(name))

    def _load(self, name):
        return Trainer.load_trainer(self.path(name), self.project.datasets, **self._shared())
