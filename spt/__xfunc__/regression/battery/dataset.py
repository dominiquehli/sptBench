import os
import re

import numpy as np
import pandas as pd

from spt.task.cfg import SPT_DATE, __pool
from spt.task.regression import CLUSTERS, FEATURES_ALL, INDEX, __xtrain_samples


def create_clusters(symbol):
    if not isinstance(CLUSTERS, list) or [str(c) for c in CLUSTERS] != ['0']:
        raise ValueError(f'{symbol}: battery point tasks require CLUSTERS = [0]')
    return {'0': []}


def load_point_csv(symbol, cluster):
    path = os.path.join(__pool, f'{symbol}.csv')
    frame = pd.read_csv(path, dtype={INDEX: 'int64'})
    frame = frame.loc[frame[INDEX] <= SPT_DATE].set_index(INDEX).sort_index()
    frame = frame.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    for name in FEATURES_ALL:
        ratio = re.fullmatch(r'(.+)_-(>+)_(.+)', name)
        if ratio:
            left, lag, right = ratio.groups()
            # A_->_B uses B at this point and A at the preceding integer point.
            prior = frame[left].reindex(frame.index - len(lag)).to_numpy()
            frame[name] = frame[right] / prior
    frame = frame[FEATURES_ALL].replace([np.inf, -np.inf], np.nan)
    start, end = int(frame.index[0]), int(frame.index[-1])
    if __xtrain_samples is not None:
        start = max(start, end - __xtrain_samples + 1)
    # Retain observed history for causal fills. Restore missing positions inside the experiment.
    axis = frame.index[frame.index < start].append(pd.RangeIndex(start, end + 1, name=INDEX))
    return {symbol: frame.reindex(axis)}
