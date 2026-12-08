import os

import pandas as pd

from spt.task.cfg import BENCH, SPT_DATE
from spt.task.cfg import (
    __cfg,
    __pool,
)
from spt.task.regression import CLASSES, TARGETS, _INDEX

POOL_DATE_FILE = os.path.join(__pool, '..', '__date__.txt')
POOL_LIST_FILE = os.path.join(BENCH, __cfg[':pool_index']) if __cfg.get(':pool_index') \
    else os.path.join(__pool, '..', '__index__.txt')


def get_trade_dates():
    with open(POOL_DATE_FILE, 'r', encoding='utf-8') as f:
        trade_dates = [int(line.strip().replace('-', '')) for line in f if line.strip()]
    trade_dates = pd.Index(trade_dates, dtype='int64').unique().sort_values()
    return trade_dates[trade_dates <= SPT_DATE]


def read_data_day_csv(symbol: str, end: int):
    input_file = str(os.path.join(__pool, f'{symbol}.csv'))
    types = {_INDEX: str}
    if CLASSES is not None:
        types[TARGETS[0]] = 'string'
    df = pd.read_csv(input_file, comment=',', dtype=types)
    df[_INDEX] = df[_INDEX].str.replace('-', '', regex=False).astype('int64')
    return df.loc[df[_INDEX] <= end].set_index(_INDEX).sort_index()
