from typing import List, Dict

import numpy as np
import pandas as pd

from spt.task.regression import CLASSES, SCHEMA_FEATURES, FEATURES_ALL, TARGETS
from ..dataset import merge_data, prepare_dataset as prepare_dataset_day
from ._data import get_trade_dates, read_data_day_csv


def load_data_day_csv(
        symbol: str,
        cluster: List[str]
) -> Dict[
    str, pd.DataFrame
]:
    data = {}
    trade_dates = get_trade_dates()
    end = trade_dates[-1]
    for key in dict.fromkeys(cluster + [symbol]):
        df = read_data_day_csv(key, end).reindex(trade_dates)
        columns = FEATURES_ALL
        if CLASSES is not None:
            columns = SCHEMA_FEATURES
            labels = df[TARGETS[0]] if key == symbol else None
            df = df.drop(columns=TARGETS, errors='ignore')
        df = df.apply(pd.to_numeric, errors='coerce')
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        for feature in columns:
            items = feature.split('_')
            if len(items) != 3:
                continue
            left, middle, right = items
            if middle.startswith('->'):
                n_days = middle.count('>')
                df[feature] = df[right] / df[left].shift(n_days) - 1
            elif middle == '-':
                if right == '^max':
                    df[feature] = 1 - df[['Open', 'Close']].max(axis=1, skipna=False) / df[left]
                elif right == '^min':
                    df[feature] = 1 - df[['Open', 'Close']].min(axis=1, skipna=False) / df[left]
                elif right == '~max':
                    df[feature] = df[['Open', 'Close']].max(axis=1, skipna=False) / df[left] - 1
                elif right == '~min':
                    df[feature] = df[['Open', 'Close']].min(axis=1, skipna=False) / df[left] - 1
                else:
                    df[feature] = df[right] / df[left] - 1
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        data[key] = df[columns]
        if CLASSES is not None and key == symbol:
            data[key] = data[key].assign(**{TARGETS[0]: labels})
    return data
