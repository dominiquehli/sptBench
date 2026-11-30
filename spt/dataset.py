#!/usr/bin/env python3

import importlib
import json
import os.path

import torch

import spt.task.xfunc
from spt.task.cfg import (
    __domain,
    __mode,
)
from spt.task.path import (
    get_cluster_file,
    get_dataset_data_file,
    get_dataset_meta_file,
)
from spt.task.regression import CLUSTERS, FEATURES, STEPS, TARGETS, WINDOWS
from spt.task.regression import (
    __xtrain_evaluation,
    __xtrain_tail,
)


__xfunc_domain = importlib.import_module(f'spt.__xfunc__.regression.{__domain}')
create_clusters = __xfunc_domain.create_clusters


def dataset_create(symbol: str):
    print(f'-> {symbol}: creating dataset...')
    __xfunc_domain_dataset_load_data = getattr(__xfunc_domain, spt.task.xfunc.__xfunc_domain_dataset_load_data)
    __xfunc_domain_dataset_merge_data = getattr(__xfunc_domain, spt.task.xfunc.__xfunc_domain_dataset_merge_data)
    __xfunc_domain_dataset_prepare = getattr(__xfunc_domain, spt.task.xfunc.__xfunc_domain_dataset_prepare)

    data = {f'{__mode}': {}}
    meta = {'features': {}, 'samples': {}}

    clusters = create_clusters(symbol)
    for cluster in CLUSTERS:
        if cluster != 0 and cluster != '0':
            with open(get_cluster_file(symbol, cluster), 'w', encoding='utf-8') as f:
                f.write(''.join(f'{key}\n' for key in clusters[cluster]))

    # Load and align each sequence once for all candidate clusters
    symbols = list(dict.fromkeys(key for cluster in CLUSTERS for key in clusters[str(cluster)]))
    cluster_data = __xfunc_domain_dataset_load_data(symbol, symbols)
    cluster_meta, scaled_df = __xfunc_domain_dataset_merge_data(symbol, cluster_data)
    for key in ['end', 'max_values', 'min_values', 'means', 'scales', 'fit_end', 'label_keys']:
        meta[key] = cluster_meta[key]
    meta['time_keys'] = cluster_meta['keys']
    meta['keys'] = cluster_meta['test_keys']
    if __xtrain_evaluation:
        meta['eval_keys'] = cluster_meta['eval_keys']
        meta['eval_actuals'] = cluster_meta['eval_actuals']
        if 'minmax_ranges' in cluster_meta:
            meta['minmax_ranges'] = cluster_meta['minmax_ranges']

    for step in STEPS:
        for window in WINDOWS:
            X, y, X_rest, X_target, keys = __xfunc_domain_dataset_prepare(
                TARGETS, scaled_df, step, window, meta['label_keys']
            )
            eval_start = len(y) - __xtrain_evaluation
            test_start = eval_start - __xtrain_tail
            sample = {
                'train_keys': keys['labels'][:test_start],
                'test_keys': keys['labels'][test_start:eval_start],
                'train_origins': keys['origins'][:test_start],
                'test_origins': keys['origins'][test_start:eval_start],
                'rest_origins': keys['rest_origins'],
                'target_origin': keys['target_origin'],
            }
            if __xtrain_evaluation:
                sample['eval_keys'] = keys['labels'][eval_start:]
                sample['eval_origins'] = keys['origins'][eval_start:]
            meta['samples'].setdefault(f's{step}', {})[f'w{window}'] = sample

            for cluster in CLUSTERS:
                feature_map = {key: cluster_meta['feature_map'][key]
                               for key in clusters[str(cluster)] + [symbol]}
                for label, features in FEATURES.items():
                    feature_cols = [cols[feature] for cols in feature_map.values()
                                    for feature in features]
                    feature_idx = [scaled_df.columns.get_loc(col) for col in feature_cols]
                    meta['features'].setdefault(str(cluster), {})[label] = feature_cols

                    train_X = X[:test_start, :, feature_idx]
                    test_X = X[test_start:eval_start, :, feature_idx]
                    train_y = y[:test_start]
                    test_y = y[test_start:eval_start]

                    path = data[f'{__mode}'].setdefault(f's{step}', {}) \
                        .setdefault(cluster, {}).setdefault(f'w{window}', {})
                    path[label] = {
                        'test_X': torch.from_numpy(test_X),
                        'test_y': torch.from_numpy(test_y),
                        'train_X': torch.from_numpy(train_X),
                        'train_y': torch.from_numpy(train_y),
                        'X_rest': torch.from_numpy(X_rest[:, :, feature_idx]),
                        'X_target': torch.from_numpy(X_target[:, :, feature_idx]),
                    }
                    if __xtrain_evaluation:
                        path[label]['eval_X'] = torch.from_numpy(X[eval_start:, :, feature_idx])
                        path[label]['eval_y'] = torch.from_numpy(y[eval_start:])

    data_file = get_dataset_data_file(symbol)
    torch.save(data, data_file)
    meta_file = get_dataset_meta_file(symbol)
    with open(meta_file, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    print(f'-> {symbol}: dataset {os.path.basename(data_file)} created')
