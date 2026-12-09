from functools import partial
from typing import Callable, NamedTuple

import numpy as np


def _random_state(seed):
    if seed is not None and seed >= 1 << 32:
        return np.random.RandomState([seed & 0xffffffff, seed >> 32])
    return seed


class ModelSpec(NamedTuple):
    backend: str
    factory: Callable
    stochastic: bool
    protocols: tuple
    seed_value: Callable = _random_state
    metadata: Callable | None = None
    require_dependency: Callable | None = None

    def __call__(self, *args, **kwargs):
        return self.factory(*args, **kwargs)


def neural(factory, **params):
    return ModelSpec('torch', partial(factory, **params), True, ('temporal', 'static'))


def sklearn_model(factory, *, stochastic=False, seed_value=_random_state, metadata=None, require_dependency=None, **params):
    return ModelSpec('sklearn', partial(factory, **params), stochastic, ('static',), seed_value, metadata, require_dependency)


def __getattr__(name):
    if name == 'MODELS':
        from .pool import MODELS
        return MODELS
    raise AttributeError(name)


__all__ = ['ModelSpec', 'MODELS', 'neural', 'sklearn_model']
