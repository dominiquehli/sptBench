import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from spt.task.cfg import BENCH, SPT_INDEX, __cfg, __pool
from spt.task.train import CLASSES, CLUSTERS, TARGETS, _INDEX

DAYS = 20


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


def __process_stock_data(stock):
    symbol, trade_dates = stock
    try:
        df = __read_csv(symbol, trade_dates[-1])
        df = df.reindex(trade_dates)
        return symbol, df, None
    except OSError as e:
        return symbol, None, str(e)


def create_clusters(symbol: str, fit_end):
    cluster_map = {
        'o': 'Open',
        'c': 'Close',
        'h': 'High',
        'l': 'Low',
        'v': 'Volume',
    }
    if not isinstance(CLUSTERS, list) or not CLUSTERS:
        raise ValueError('CLUSTERS must be a non-empty list')
    for cluster in CLUSTERS:
        if (type(cluster) is int and cluster == 0) or cluster == '0':
            continue
        if (not isinstance(cluster, str) or len(cluster) < 2 or cluster[0] not in cluster_map
                or cluster[1] == '0' or not cluster[1:].isascii() or not cluster[1:].isdigit()):
            raise ValueError(f'Invalid cluster {cluster!r}: expected 0 or oN, cN, hN, lN, vN (N > 0)')
        if CLASSES is not None and cluster_map[cluster[0]] in TARGETS:
            raise ValueError(f'Cluster {cluster!r} cannot use the classification target')
    if len(set(map(str, CLUSTERS))) != len(CLUSTERS):
        raise ValueError('Duplicate clusters found in CLUSTERS')
    if CLUSTERS == [0] or CLUSTERS == ['0']:
        return {'0': []}

    trade_dates = __trade_dates()
    trade_dates = trade_dates[trade_dates <= fit_end]
    recent_dates = trade_dates[-(DAYS + 1):]

    pool_list = os.path.join(BENCH, __cfg[':pool_index']) if __cfg.get(':pool_index') else os.path.join(__pool, '..', '__index__.txt')
    with open(pool_list, 'r', encoding='utf-8') as f:
        symbols = [line.strip() for line in f if line.strip()]
    symbols = sorted(set(symbols + [symbol]))

    args = [(key, recent_dates) for key in symbols]
    with Pool(min(10, len(args))) as p:
        results = p.map(__process_stock_data, args)
    data = {}
    for key, df, error in results:
        if error is not None:
            if key == symbol:
                raise ValueError(f'{symbol}: cannot load target data for cluster selection: {error}')
            print(f'    --> {key}: skipped in cluster selection ({error})')
            continue
        data[key] = df

    clusters = {}
    corrs = {}
    for cluster in CLUSTERS:
        if cluster == 0 or cluster == '0':
            clusters['0'] = []
            continue
        col = cluster_map[cluster[0]]
        top = int(cluster[1:])
        if col not in corrs:
            value_dict = {}
            for key, df in data.items():
                values = pd.to_numeric(df[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
                changes = values.pct_change(fill_method=None).iloc[1:]
                changes = changes.replace([np.inf, -np.inf], np.nan)
                if changes.isna().any():
                    continue
                value_dict[key] = changes
            matrix = pd.DataFrame(value_dict)
            ref = matrix[symbol]
            if ref.nunique() < 2:
                corr = pd.Series(dtype=float)
            else:
                matrix = matrix.loc[:, matrix.nunique() > 1]
                corr = matrix.corrwith(ref, method='spearman')
                corr = corr.drop(symbol).dropna()
                corr = corr[corr > 0]
            corrs[col] = corr
        clusters[cluster] = sorted(corrs[col].nlargest(top).index.tolist())
        if len(clusters[cluster]) < top:
            print(f'    --> {symbol}: cluster={cluster}, {len(clusters[cluster])}/{top} correlated stocks found')

    return clusters
