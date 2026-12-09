import os

import pandas as pd

from spt.task.cfg import SPT_INDEX, __pool
from spt.task.train import _INDEX, SCHEMA_FEATURES


def __trade_dates():
    with open(os.path.join(__pool, '..', '__date__.txt'), 'r', encoding='utf-8') as f:
        trade_dates = [int(line.strip().replace('-', '')) for line in f if line.strip()]
    trade_dates = pd.Index(trade_dates, dtype='int64').unique().sort_values()
    return trade_dates[trade_dates <= int(SPT_INDEX.replace('-', ''))]


def __read_csv(symbol: str, end: int):
    input_file = os.path.join(__pool, f'{symbol}.csv')
    types = {_INDEX: str}
    df = pd.read_csv(input_file, comment=',', dtype=types)
    df[_INDEX] = df[_INDEX].str.replace('-', '', regex=False).astype('int64')
    return df.loc[df[_INDEX] <= end].set_index(_INDEX).sort_index()


def load_direction(symbol, cluster):
    dates = __trade_dates()
    data = {}
    for key in dict.fromkeys([symbol, *cluster]):
        frame = __read_csv(key, dates[-1]).reindex(dates)
        values = frame[SCHEMA_FEATURES].copy()
        if key == symbol:
            close = frame['Close']
            previous = close.shift(1)
            values['Direction'] = close.gt(previous).astype('Int64').where(close.notna() & previous.notna())
        data[key] = values
    return data
