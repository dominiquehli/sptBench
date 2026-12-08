from typing import List, Dict

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from spt.task.regression import CLASSES, SCHEMA_FEATURES, TARGETS, FEATURES_ZFILL, STEPS, WINDOWS, __xtrain_normalizer


def normalize(merged, fit_part, target_cols):
    if fit_part.empty or fit_part.count().min() == 0:
        raise ValueError('Insufficient observed training data to fit the normalizer')
    method = 'standard' if __xtrain_normalizer in (None, 'default') else __xtrain_normalizer
    params = {'method': method, 'columns': list(merged.columns)}
    min_values = dict.fromkeys(TARGETS if target_cols else (), 0.0)
    max_values = min_values.copy()
    means = min_values.copy()
    scales = min_values.copy()
    ranges = {}
    if method == 'disable':
        scaled = merged.astype(np.float32)
    elif method == 'log1p':
        scaled = np.log1p(merged.clip(lower=-0.99).astype(np.float32))
        params['lower'] = -0.99
    else:
        scaler = MinMaxScaler() if method == 'minmax' else StandardScaler()
        scaler.fit(fit_part)
        scaled = pd.DataFrame(scaler.transform(merged).astype(np.float32),
                              index=merged.index, columns=merged.columns)
        if method == 'minmax':
            params.update(scale=scaler.scale_.tolist(), offset=scaler.min_.tolist())
            for target, col in zip(TARGETS, target_cols):
                i = merged.columns.get_loc(col)
                min_values[target], max_values[target] = scaler.data_min_[i], scaler.data_max_[i]
                ranges[target] = 1 / scaler.scale_[i]
        else:
            params.update(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist())
            for target, col in zip(TARGETS, target_cols):
                i = merged.columns.get_loc(col)
                means[target], scales[target] = scaler.mean_[i], scaler.scale_[i]
    return scaled, {'normalizer': params, 'min_values': min_values, 'max_values': max_values,
                    'means': means, 'scales': scales, 'minmax_ranges': ranges}


def merge_data(symbol: str, data: Dict[str, pd.DataFrame], split):
    axis = data[symbol].index
    if CLASSES is not None:
        class_labels = data[symbol][TARGETS[0]]
        columns = SCHEMA_FEATURES
        data = {key: frame[columns] for key, frame in data.items()}
    feature_map = {
        key: {col: f'__target_{col}' if key == symbol else f'{key}_{col}' for col in df.columns}
        for key, df in data.items()
    }
    start = split['train'][0] - max(WINDOWS) - max(STEPS) + 1
    end = (split['validation'] or split['selection'])[-1]
    index = axis[start:end + 1]
    first = data[symbol].first_valid_index()
    if first is None or index[0] < first:
        raise ValueError(f'{symbol}: insufficient observed history for the requested train interval')
    observed = pd.concat([df.reindex(axis[:end + 1]).rename(columns=feature_map[key])
                          for key, df in data.items()], axis=1)
    merged = observed.copy()
    for cols in feature_map.values():
        first = observed[list(cols.values())].first_valid_index()
        if first is None:
            raise ValueError(f'{symbol}: no observed records for {list(cols.values())}')
        for col, name in cols.items():
            merged[name] = merged[name].fillna(0) if col in (FEATURES_ZFILL or []) else merged[name].ffill()
        merged.loc[merged.index < first, list(cols.values())] = np.nan

    target_cols = [feature_map[symbol][target] for target in TARGETS] if CLASSES is None else []
    fit_end = axis[split['selection'][0] - max(STEPS)]
    merged = merged.loc[index]
    observed = observed.loc[index]
    fit = observed.loc[:fit_end]
    scaled, meta = normalize(merged, fit, target_cols)
    # Share availability across candidates without removing rows from the time axis.
    inputs_valid = merged.notna().all(axis=1).rolling(max(WINDOWS)).sum().eq(max(WINDOWS))
    valid = observed[target_cols].notna().all(axis=1) if CLASSES is None else class_labels.loc[index].notna()
    for step in STEPS:
        valid &= inputs_valid.shift(step, fill_value=False)
    planned = split['train'] + split['selection'] + split['validation']
    labels = [int(axis[i]) for i in planned if valid.at[axis[i]]]
    meta.update(end=int(index[-1]), time_keys=index.tolist(), label_keys=labels,
                fit_end=int(fit_end), fit_keys=fit.index.tolist(), feature_map=feature_map)
    return meta, scaled


def prepare_dataset(
        targets: List[str],
        scaled_df: pd.DataFrame,
        step: int,
        window: int,
        label_keys: List[int],
        class_labels=None,
):
    X, y = [], []
    max_range = len(scaled_df) - window - step + 1
    target_cols = [f'__target_{t}' for t in targets]
    feature_cols = [c for c in scaled_df.columns]

    keys = {'labels': [], 'origins': [], 'rest_origins': [], 'target_origin': int(scaled_df.index[-1])}
    label_keys = set(label_keys)
    for i in range(max_range):
        target_idx = i + window + step - 1
        label_key = int(scaled_df.index[target_idx])
        if label_key not in label_keys:
            continue
        X.append(scaled_df[feature_cols].iloc[i:i + window].values)
        if class_labels is None:
            y.append(scaled_df[target_cols].iloc[target_idx].values)
        else:
            y.append([class_labels.at[label_key]])
        keys['labels'].append(label_key)
        keys['origins'].append(int(scaled_df.index[i + window - 1]))

    X_rest = []
    for i in range(max_range, max_range + step):
        if i + window > len(scaled_df):
            break
        X_rest.append(scaled_df[feature_cols].iloc[i:i + window].values)
        keys['rest_origins'].append(int(scaled_df.index[i + window - 1]))

    X_target = scaled_df.iloc[-window:][feature_cols].values

    return (
        np.array(X, dtype=np.float32),
        np.array(y, dtype=np.float32 if class_labels is None else np.int64),
        np.array(X_rest, dtype=np.float32),
        np.expand_dims(X_target.astype(np.float32), axis=0),
        keys
    )
