import numpy as np

from ._base import Sampler


class ImbLearnSampler(Sampler):
    def __init__(self, sampler):
        self.sampler = sampler

    def sample(self, fit_params):
        X = fit_params.get('X')
        y = fit_params.get('y')
        X_res, y_res = self.sampler.fit_resample(X, y)
        result = dict(fit_params)
        result['X'] = X_res
        if y is not None:
            result['y'] = y_res
        if fit_params.get('sample_weight') is not None:
            indices = getattr(self.sampler, 'sample_indices_', None)
            if indices is None:
                raise ValueError(
                    f"{type(self.sampler).__name__} creates new rows, which have no "
                    f"sample_weight. Drop the 'sample_weight' edge, or use a sampler "
                    f"that only selects existing rows."
                )
            result['sample_weight'] = np.asarray(fit_params['sample_weight'])[indices]
        return result
