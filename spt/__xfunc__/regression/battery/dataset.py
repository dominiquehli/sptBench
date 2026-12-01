import os
import re

import numpy as np
import pandas as pd

from spt.task.cfg import SPT_DATE, __pool
from spt.task.regression import CLUSTERS, FEATURES_ALL, _INDEX, __xtrain_samples


def create_clusters(symbol):
    if not isinstance(CLUSTERS, list) or [str(c) for c in CLUSTERS] != ['0']:
        raise ValueError(f'{symbol}: battery point tasks require CLUSTERS = [0]')
    return {'0': []}


def load_point_csv(symbol, cluster):
    path = os.path.join(__pool, f'{symbol}.csv')
    frame = pd.read_csv(path, dtype={_INDEX: 'int64'})
    frame = frame.loc[frame[_INDEX] <= SPT_DATE].set_index(_INDEX).sort_index()
    frame = frame.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    for name in FEATURES_ALL:
        ratio = re.fullmatch(r'(.+)_-(>+)_(.+)', name)
        if ratio:
            left, lag, right = ratio.groups()
            prior = frame[left].reindex(frame.index - len(lag)).to_numpy()
            frame[name] = frame[right] / prior
    frame = frame[FEATURES_ALL].replace([np.inf, -np.inf], np.nan)
    start, end = int(frame.index[0]), int(frame.index[-1])
    if __xtrain_samples is not None:
        start = max(start, end - __xtrain_samples + 1)
    axis = frame.index[frame.index < start].append(pd.RangeIndex(start, end + 1, name=_INDEX))
    return {symbol: frame.reindex(axis)}


def load_cycling_csv(symbol, cluster):
    path = os.path.join(__pool, symbol, 'cycling_wExpansion.csv')
    frame = pd.read_csv(path, usecols=FEATURES_ALL, nrows=SPT_DATE + 1, skip_blank_lines=False)
    frame.index.name = _INDEX
    return {symbol: frame[FEATURES_ALL]}
