import os

import numpy as np
import pandas as pd

from spt.task.cfg import SPT_INDEX, __objective, __pool
from spt.task.train import FEATURES_ALL, TARGETS, _INDEX


def load_csv(symbol, cluster):
    """Read independent numeric records in file order, with an optional Group column."""
    types = {_INDEX: 'int64', 'Group': 'string'}
    if __objective == 'classification':
        types[TARGETS[0]] = 'string'
    frame = pd.read_csv(os.path.join(__pool, f'{symbol}.csv'), float_precision='round_trip',
                        dtype=types)
    if SPT_INDEX is not None:
        frame = frame.loc[frame[_INDEX] <= int(SPT_INDEX)]
    frame = frame.set_index(_INDEX)
    if _INDEX in FEATURES_ALL or 'Group' in FEATURES_ALL:
        raise ValueError('Static record and group identifiers must be separate from numeric features and targets')
    groups = frame['Group'].tolist() if 'Group' in frame else None
    if groups is not None and frame['Group'].isna().any():
        raise ValueError('Missing Group identifier')
    columns = [c for c in FEATURES_ALL if __objective != 'classification' or c not in TARGETS]
    values = frame[columns].apply(pd.to_numeric, errors='raise').replace([np.inf, -np.inf], np.nan)
    if __objective == 'classification':
        values[TARGETS[0]] = frame[TARGETS[0]]
    return values, groups
