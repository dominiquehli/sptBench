import os

import numpy as np
import pandas as pd

from spt.task.cfg import SPT_DATE, __pool
from spt.task.regression import FEATURES_ALL, _INDEX


def load_csv(symbol, cluster):
    """Read independent numeric records in file order, with an optional Group column."""
    frame = pd.read_csv(os.path.join(__pool, f'{symbol}.csv'), float_precision='round_trip',
                        dtype={_INDEX: 'int64', 'Group': 'string'})
    if SPT_DATE is not None:
        frame = frame.loc[frame[_INDEX] <= SPT_DATE]
    frame = frame.set_index(_INDEX)
    if _INDEX in FEATURES_ALL or 'Group' in FEATURES_ALL:
        raise ValueError('Static record and group identifiers must be separate from numeric features and targets')
    groups = frame['Group'].tolist() if 'Group' in frame else None
    if groups is not None and frame['Group'].isna().any():
        raise ValueError('Missing Group identifier')
    values = frame[FEATURES_ALL].apply(pd.to_numeric, errors='raise').replace([np.inf, -np.inf], np.nan)
    return values, groups
