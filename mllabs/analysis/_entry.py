from ._metric import MetricAnalyzer


class ProjectAnalysis:
    def __init__(self, project):
        self._project = project

    def metric(self, experimenter, collector):
        return MetricAnalyzer(self._project._current_experimenter(experimenter), collector)
