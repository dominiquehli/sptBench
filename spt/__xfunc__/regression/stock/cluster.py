import re
from multiprocessing import Pool

import numpy as np
import pandas as pd

from spt.task.regression import CLUSTERS, TARGETS, __xtrain_evaluation
from ._data import POOL_LIST_FILE, get_trade_dates, read_data_day_csv
from .dataset import get_sample_split, load_data_day_csv

DAYS = 20


def __process_stock_data(stock):
    symbol, trade_dates = stock
    try:
        df = read_data_day_csv(symbol, trade_dates[-1])
        df = df.reindex(trade_dates)
        return symbol, df, None
    except OSError as e:
        return symbol, None, str(e)


def create_clusters(symbol: str):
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
        if not isinstance(cluster, str) or not re.fullmatch(r'[ochlv][1-9][0-9]*', cluster):
            raise ValueError(f'Invalid cluster {cluster!r}: expected 0 or oN, cN, hN, lN, vN (N > 0)')
    if len(set(map(str, CLUSTERS))) != len(CLUSTERS):
        raise ValueError('Duplicate clusters found in CLUSTERS')
    if CLUSTERS == [0] or CLUSTERS == ['0']:
        return {'0': []}

    if __xtrain_evaluation:
        # The last real labels determine the split before peer membership is known.
        target = load_data_day_csv(symbol, [])[symbol]
        _, _, fit_end = get_sample_split(symbol, target[TARGETS].notna().all(axis=1))
        trade_dates = target.index[target.index <= fit_end]
    else:
        trade_dates = get_trade_dates()
    recent_dates = trade_dates[-(DAYS + 1):]

    with open(POOL_LIST_FILE, 'r', encoding='utf-8') as f:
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
