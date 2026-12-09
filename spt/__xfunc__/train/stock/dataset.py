import os
from typing import List, Dict

import numpy as np
import pandas as pd

from spt.task.cfg import SPT_INDEX, __pool
from spt.task.train import CLASSES, FEATURES_ALL, SCHEMA_FEATURES, TARGETS, _INDEX


def __trade_dates():
    with open(os.path.join(__pool, '..', '__date__.txt'), 'r', encoding='utf-8') as f:
        trade_dates = [int(line.strip().replace('-', '')) for line in f if line.strip()]
    trade_dates = pd.Index(trade_dates, dtype='int64').unique().sort_values()
    return trade_dates[trade_dates <= int(SPT_INDEX.replace('-', ''))]


def __read_csv(symbol: str, end: int):
    input_file = os.path.join(__pool, f'{symbol}.csv')
    types = {_INDEX: str}
    if CLASSES is not None:
        types[TARGETS[0]] = 'string'
    df = pd.read_csv(input_file, comment=',', dtype=types)
    df[_INDEX] = df[_INDEX].str.replace('-', '', regex=False).astype('int64')
    return df.loc[df[_INDEX] <= end].set_index(_INDEX).sort_index()


def load_data_day_csv(
        symbol: str,
        cluster: List[str]
) -> Dict[
    str, pd.DataFrame
]:
    data = {}
    trade_dates = __trade_dates()
    end = trade_dates[-1]
    for key in dict.fromkeys(cluster + [symbol]):
        df = __read_csv(key, end).reindex(trade_dates)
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
