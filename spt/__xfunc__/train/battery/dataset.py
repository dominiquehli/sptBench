import os

import numpy as np
import pandas as pd

from spt.task.cfg import SPT_INDEX, __pool
from spt.task.train import CLASSES, CLUSTERS, SCHEMA_FEATURES, FEATURES_ALL, TARGETS, _INDEX


def create_clusters(symbol, fit_end):
    if not isinstance(CLUSTERS, list) or [str(c) for c in CLUSTERS] != ['0']:
        raise ValueError(f'{symbol}: battery point tasks require CLUSTERS = [0]')
    return {'0': []}


def load_point_csv(symbol, cluster):
    symbols = [symbol] if CLASSES is None else dict.fromkeys([symbol, *cluster])
    return {key: __read_point(key, key == symbol) for key in symbols}


def __read_point(symbol, is_target):
    path = os.path.join(__pool, f'{symbol}.csv')
    types = {_INDEX: 'int64'}
    columns = FEATURES_ALL
    if CLASSES is not None:
        types[TARGETS[0]] = 'string'
        columns = SCHEMA_FEATURES
    frame = pd.read_csv(path, dtype=types)
    frame = frame.loc[frame[_INDEX] <= int(SPT_INDEX)].set_index(_INDEX).sort_index()
    if CLASSES is not None:
        labels = frame[TARGETS[0]] if is_target else None
        frame = frame.drop(columns=TARGETS, errors='ignore')
    frame = frame.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    for name in columns:
        start = name.rfind('_-')
        while start > 0 and '\n' not in name:
            lag, _, right = name[start + 2:].partition('_')
            if right and lag and not lag.strip('>'):
                prior = frame[name[:start]].reindex(frame.index - len(lag)).to_numpy()
                frame[name] = frame[right] / prior
                break
            start = name.rfind('_-', 0, start)
    frame = frame[columns].replace([np.inf, -np.inf], np.nan)
    start, end = int(frame.index[0]), int(frame.index[-1])
    if CLASSES is not None and is_target:
        frame[TARGETS[0]] = labels
    return frame.reindex(pd.RangeIndex(start, end + 1, name=_INDEX))


def load_cycling_csv(symbol, cluster):
    path = os.path.join(__pool, symbol, 'cycling_wExpansion.csv')
    frame = pd.read_csv(path, usecols=FEATURES_ALL, dtype={TARGETS[0]: 'string'} if CLASSES is not None else None,
                        nrows=int(SPT_INDEX) + 1, skip_blank_lines=False)
    frame.index.name = _INDEX
    return {symbol: frame[FEATURES_ALL]}
