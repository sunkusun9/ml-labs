from ._metric import MetricAnalyzer
from ._stacking import StackingAnalyzer


class ProjectAnalysis:
    def __init__(self, project):
        self._project = project

    def metric(self, experimenter, collector):
        return MetricAnalyzer(self._project._experimenter_records(experimenter), collector)

    def stacking(self, experimenter, collector):
        return StackingAnalyzer(self._project._current_experimenter(experimenter), collector)
