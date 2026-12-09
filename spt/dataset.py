#!/usr/bin/env python3

import json
import os.path
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd
import torch

from spt.task import xfunc
from spt.split import split_records
from spt.task.cfg import __mode, __protocol
from spt.task.path import get_cluster_file, get_dataset_data_file, get_dataset_meta_file
from spt.task.train import CLASSES, CLUSTERS, FEATURES, FEATURES_ZFILL, SCHEMA_FEATURES, STEPS, TARGETS, WINDOWS
from spt.task.train import __xtrain_refit, __xtrain_split
from spt.__xfunc__.train.dataset import normalize


__phases = (('train', 'train'), ('selection', 'selection'), ('validation', 'eval'))


def __encode_labels(labels):
    encoding = {label: i for i, label in enumerate(CLASSES)}
    indices = []
    for key, label in labels.items():
        if pd.isna(label):
            indices.append(pd.NA)
            continue
        try:
            value = Decimal(label) if isinstance(label, str) else label
            if isinstance(value, (bool, np.bool_)) or value not in encoding:
                raise KeyError(label)
            indices.append(encoding[value])
        except (InvalidOperation, KeyError) as error:
            raise ValueError(f'Undeclared class {label!r} at sample {key}') from error
    return pd.array(indices, dtype='Int64')


def __class_counts(labels, split, context=''):
    counts = {phase: np.bincount(labels[prefix], minlength=len(CLASSES)).tolist() for phase, prefix in __phases}
    missing = [c for c, count in zip(CLASSES, counts['train']) if count == 0]
    if missing:
        raise ValueError(f'Round {split["round"]} fold {split["fold"]}{context}: training data missing classes {missing}')
    return counts


def dataset_splits(symbol):
    load = xfunc.get_domain_xfunc(xfunc.__xfunc_domain_dataset_load_data)
    if __protocol == 'static':
        records, groups = load(symbol, [])
    else:
        records = load(symbol, [])[symbol]
        groups = None
    if CLASSES is not None:
        records = records.copy()
        records[TARGETS[0]] = __encode_labels(records[TARGETS[0]])
    if records.index.has_duplicates:
        raise ValueError(f'{symbol}: duplicate record keys')
    size, history = len(records), 0
    if __protocol == 'temporal':
        inputs = records if CLASSES is None else records[SCHEMA_FEATURES]
        first = inputs.first_valid_index()
        if first is None:
            raise ValueError(f'{symbol}: no observed records before the cutoff')
        # A forward-filled column needs its first observation; a zero-filled column does not.
        for col in inputs.columns:
            if col not in (FEATURES_ZFILL or []):
                key = inputs[col].first_valid_index()
                if key is None:
                    raise ValueError(f'{symbol}: no observed history for {col!r}')
                first = max(first, key)
        history = records.index.get_loc(first) + max(WINDOWS) + max(STEPS) - 1
        if __xtrain_split.get('type', 'chronological') == 'chronological' and __xtrain_split.get('validation', 0) == 0:
            valid_keys = records.index[records[TARGETS].notna().all(axis=1)]
            if valid_keys.empty:
                raise ValueError(f'{symbol}: no record with all targets observed before the cutoff')
            size = records.index.get_loc(valid_keys[-1]) + 1
    for split in split_records(size, __protocol, __xtrain_split, groups, history):
        yield records, groups, split


def __partition(meta, records, split, valid):
    axis = records.index
    actual = {}
    for phase, prefix in __phases:
        positions = [pos for pos in split[phase] if axis[pos] in valid]
        if split[phase] and not positions:
            if phase == 'train' and CLASSES is not None:
                context = f' step {STEPS[0]} window {WINDOWS[0]}' if __protocol == 'temporal' else ''
                raise ValueError(f'Round {split["round"]} fold {split["fold"]}{context}: training data missing classes {CLASSES}')
            raise ValueError(f'No eligible {phase} samples in fold {split["fold"]}')
        keys = axis.take(positions).tolist()
        meta['split']['actual_positions'][phase] = positions
        meta['split']['actual_counts'][phase] = len(keys)
        meta['split']['planned_counts'][phase] = len(split[phase])
        actual[prefix] = keys
        if phase != 'train':
            meta[prefix + '_actuals'] = {t: records.loc[keys, t].tolist() for t in TARGETS}
            if CLASSES is not None:
                labels = meta[prefix + '_actuals'][TARGETS[0]]
                meta[prefix + '_actuals'][TARGETS[0]] = [CLASSES[i] for i in labels]
    meta.update(selection_keys=actual['selection'], eval_keys=actual['eval'])
    return actual


def __check_origins(step, sample, fit_end):
    last_label = sample['train_keys'][-1]
    for phase in ('selection', 'eval'):
        for origin, label in zip(sample[phase + '_origins'], sample[phase + '_keys']):
            if last_label > origin:
                raise ValueError(f'STEP={step}: observed label {last_label} is later than prediction origin {origin}')
            if fit_end > origin:
                raise ValueError(f'STEP={step}: normalizer fit cutoff {fit_end} is later than prediction origin {origin}')
            last_label = label


def __temporal(symbol, records, split, meta):
    fit_end = records.index[split['selection'][0] - max(STEPS)]
    create_clusters = xfunc.get_domain_xfunc('create_clusters')
    clusters = create_clusters(symbol, fit_end)
    symbols = list(dict.fromkeys(key for group in clusters.values() for key in group))
    for cluster in CLUSTERS:
        if str(cluster) != '0':
            with open(get_cluster_file(symbol, cluster), 'w', encoding='utf-8') as f:
                f.writelines(f'{key}\n' for key in clusters[str(cluster)])
    frames = {symbol: records}
    if symbols:
        load = xfunc.get_domain_xfunc(xfunc.__xfunc_domain_dataset_load_data)
        frames = load(symbol, symbols)
        if CLASSES is not None:
            frames = {**frames, symbol: records}
    merge = xfunc.get_domain_xfunc(xfunc.__xfunc_domain_dataset_merge_data)
    prepare = xfunc.get_domain_xfunc(xfunc.__xfunc_domain_dataset_prepare)
    state, scaled = merge(symbol, frames, split)
    meta.update(state)
    actual = __partition(meta, records, split, set(meta['label_keys']))
    prepare_args = {}
    if CLASSES is not None:
        meta.update(objective='classification', classes=list(CLASSES),
                    class_encoding={str(label): i for i, label in enumerate(CLASSES)})
        prepare_args['class_labels'] = records[TARGETS[0]]
    data = {}
    for step in STEPS:
        for window in WINDOWS:
            X, y, rest, target_X, keys = prepare(TARGETS, scaled, step, window, meta['label_keys'], **prepare_args)
            lookup = {key: i for i, key in enumerate(keys['labels'])}
            indices = {phase: [lookup[k] for k in part] for phase, part in actual.items()}
            sample = {'rest_origins': keys['rest_origins'], 'target_origin': keys['target_origin']}
            for phase, idx in indices.items():
                sample[phase + '_keys'] = actual[phase]
                sample[phase + '_origins'] = [keys['origins'][i] for i in idx]
            if CLASSES is not None:
                labels = {phase: y[idx, 0] for phase, idx in indices.items()}
                sample['class_counts'] = __class_counts(labels, split, f' step {step} window {window}')
            __check_origins(step, sample, meta['fit_end'])
            meta['samples'].setdefault(f's{step}', {})[f'w{window}'] = sample
            for cluster in CLUSTERS:
                maps = [meta['feature_map'][k] for k in clusters[str(cluster)] + [symbol]]
                tags = data.setdefault(f's{step}', {}).setdefault(cluster, {}).setdefault(f'w{window}', {})
                for tag, features in FEATURES.items():
                    cols = [m[f] for m in maps for f in features]
                    meta['features'].setdefault(str(cluster), {})[tag] = cols
                    selected = [scaled.columns.get_loc(col) for col in cols]
                    Xi = X[:, :, selected]
                    batch = {'X_rest': torch.from_numpy(rest[:, :, selected]),
                             'X_target': torch.from_numpy(target_X[:, :, selected])}
                    for phase, idx in indices.items():
                        batch[phase + '_X'] = torch.from_numpy(Xi[idx])
                        batch[phase + '_y'] = torch.from_numpy(y[idx])
                    tags[tag] = batch
    return data


def __static(records, split, meta):
    cols = SCHEMA_FEATURES
    observed = records[cols + TARGETS]
    valid = set(observed.dropna().index)
    actual = __partition(meta, records, split, valid)
    labels = None
    if CLASSES is not None:
        labels = observed[TARGETS]
        observed = observed[cols]
        counts = __class_counts({phase: labels.loc[keys, TARGETS[0]].to_numpy(dtype='int64')
                                 for phase, keys in actual.items()}, split)
        meta.update(objective='classification', classes=list(CLASSES),
                    class_encoding={str(label): i for i, label in enumerate(CLASSES)}, class_counts=counts)
    scaled, state = normalize(observed, observed.loc[actual['train']], [] if labels is not None else TARGETS)
    meta.update(state, fit_keys=actual['train'], features={'0': FEATURES})
    data = {0: {'w1': __static_tensors(scaled, actual, labels)}}
    if __xtrain_refit:
        keys = actual['train'] + actual['selection'] + actual['eval']
        if labels is not None:
            data['refit_y'] = torch.from_numpy(labels.loc[keys].to_numpy(dtype='int64'))
        data['refit_raw'] = torch.from_numpy(observed.loc[keys].to_numpy(dtype='float64'))
    return {'s0': data}


def static_refit_data(meta, tensor_step):
    fit_keys = meta['fit_keys'] + meta['selection_keys']
    keys = fit_keys + meta['eval_keys']
    observed = pd.DataFrame(tensor_step['refit_raw'].numpy(), index=keys, columns=meta['normalizer']['columns'])
    labels = None
    if CLASSES is not None:
        labels = pd.DataFrame(tensor_step['refit_y'].numpy(), index=keys, columns=TARGETS)
    scaled, state = normalize(observed, observed.loc[fit_keys], [] if labels is not None else TARGETS)
    state['fit_keys'] = fit_keys
    return state, __static_tensors(scaled, {'train': fit_keys, 'eval': meta['eval_keys']}, labels)


def __static_tensors(scaled, actual, labels):
    tags = {}
    for tag, features in FEATURES.items():
        batch = {}
        for phase, keys in actual.items():
            part = scaled.loc[keys]
            batch[phase + '_X'] = torch.from_numpy(part[features].to_numpy()[:, None, :])
            y = part[TARGETS].to_numpy() if labels is None else labels.loc[keys].to_numpy(dtype='int64')
            batch[phase + '_y'] = torch.from_numpy(y)
        tags[tag] = batch
    return tags


def dataset_create(symbol, fold=None):
    if fold is None:
        folds = dataset_splits(symbol)
        fold = next(folds)
        if next(folds, None) is not None:
            raise ValueError('Pass an explicit fold to dataset_create for multi-fold experiments')
    records, groups, split = fold
    info = dict(split, planned_counts={}, actual_counts={}, actual_positions={})
    info['keys'] = {p: records.index.take(split[p]).tolist() for p in ('train', 'selection', 'validation', 'unused')}
    if groups is not None:
        info['groups'] = {p: [groups[i] for i in split[p]] for p in info['keys']}
        info['group_counts'] = {p: len(set(ids)) for p, ids in info['groups'].items()}
    meta = {'features': {}, 'samples': {}, 'split': info}
    data = __static(records, split, meta) if __protocol == 'static' else __temporal(symbol, records, split, meta)
    data_file = get_dataset_data_file(symbol)
    torch.save({__mode: data}, data_file)
    with open(get_dataset_meta_file(symbol), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    print(f'-> {symbol}: dataset {os.path.basename(data_file)} created')
