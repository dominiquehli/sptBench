from typing import List, Dict, Tuple, Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from spt.task.regression import TARGETS, FEATURES_FFILL, FEATURES_ZFILL, STEPS, WINDOWS
from spt.task.regression import (
    __xtrain_evaluation,
    __xtrain_normalizer,
    __xtrain_samples,
    __xtrain_tail,
)


def get_sample_split(symbol: str, label_valid: pd.Series):
    # All candidates must have a cold history and the same trailing real labels.
    if __xtrain_samples is not None:
        label_valid = label_valid.iloc[-__xtrain_samples:]
    first = max(WINDOWS) + max(STEPS) - 1
    keys = label_valid.index[first:]
    keys = keys[label_valid.loc[keys]]
    eval_start = len(keys) - __xtrain_evaluation
    test_start = eval_start - __xtrain_tail
    test_keys = [int(key) for key in keys[test_start:eval_start]]
    eval_keys = [int(key) for key in keys[eval_start:]]
    fit_pos = label_valid.index.get_loc(test_keys[0]) - max(STEPS)
    return test_keys, eval_keys, int(label_valid.index[fit_pos])


def merge_data(symbol: str, data: Dict[str, pd.DataFrame]) -> Tuple[
    Dict[str, Any],
    pd.DataFrame,
]:
    # ------------------------
    # ------------------------
    # Align all sequences to the target time axis
    all_keys = data[symbol].index
    feature_map = {
        key: {col: f'__target_{col}' if key == symbol else f'{key}_{col}' for col in df.columns}
        for key, df in data.items()
    }
    observed = pd.concat(
        [df.reindex(all_keys).rename(columns=feature_map[key]) for key, df in data.items()],
        axis=1
    )
    target_cols = [feature_map[symbol][target] for target in TARGETS]
    label_valid = observed[target_cols].notna().all(axis=1)

    # Fill input features only, without modifying the original observations
    merged = observed.copy()
    for key, cols in feature_map.items():
        first = observed[list(cols.values())].first_valid_index()
        for col, name in cols.items():
            if col in (FEATURES_FFILL or []):
                merged[name] = merged[name].ffill()
            elif col in (FEATURES_ZFILL or []):
                merged[name] = merged[name].fillna(0)
            else:
                merged[name] = merged[name].ffill()
        merged.loc[merged.index < first, list(cols.values())] = np.nan

    # Use the common available history; never remove an interior time position
    valid = merged.notna().all(axis=1)
    merged = merged.loc[valid.idxmax():]
    if __xtrain_samples is not None:
        merged = merged.iloc[-__xtrain_samples:]
    observed = observed.loc[merged.index]
    label_valid = label_valid.loc[merged.index]
    label_keys = [int(key) for key in merged.index[label_valid]]

    test_keys, eval_keys, fit_end = get_sample_split(symbol, label_valid)

    # Estimate scaling parameters from actual observations available at the first prediction
    fit_part = observed.loc[:fit_end]
    if __xtrain_normalizer == 'disable':
        scaled = merged.astype(np.float32).copy()
        max_values = {col: 0.0 for col in TARGETS}
        min_values = {col: 0.0 for col in TARGETS}
        means = {col: 0.0 for col in TARGETS}
        scales = {col: 0.0 for col in TARGETS}
    elif __xtrain_normalizer == 'log1p':
        clipped = merged.clip(lower=-0.99).astype(np.float32)
        scaled = np.log1p(clipped)
        max_values = {col: 1.0 for col in TARGETS}
        min_values = {col: 0.0 for col in TARGETS}
        means = {col: 0.0 for col in TARGETS}
        scales = {col: 0.0 for col in TARGETS}
    elif __xtrain_normalizer == 'minmax':
        scaler = MinMaxScaler()
        scaler.fit(fit_part)
        scaled = pd.DataFrame(
            scaler.transform(merged).astype(np.float32),
            columns=merged.columns,
            index=merged.index
        )
        min_values = {col: scaler.data_min_[merged.columns.get_loc(f'__target_{col}')] for col in TARGETS}
        max_values = {col: scaler.data_max_[merged.columns.get_loc(f'__target_{col}')] for col in TARGETS}
        means = {col: 0.0 for col in TARGETS}
        scales = {col: 0.0 for col in TARGETS}
    else:
        scaler = StandardScaler()
        scaler.fit(fit_part)

        scaled = pd.DataFrame(
            scaler.transform(merged).astype(np.float32),
            columns=merged.columns,
            index=merged.index
        )
        min_values = {col: 0.0 for col in TARGETS}
        max_values = {col: 0.0 for col in TARGETS}
        means = {col: scaler.mean_[merged.columns.get_loc(f'__target_{col}')] for col in TARGETS}
        scales = {col: scaler.scale_[merged.columns.get_loc(f'__target_{col}')] for col in TARGETS}

    # Last input time key
    end = int(scaled.index[-1])

    meta = {
        'end': end,
        'keys': [int(key) for key in scaled.index],
        'label_keys': label_keys,
        'test_keys': test_keys,
        'fit_end': fit_end,
        'max_values': max_values,
        'min_values': min_values,
        'means': means,
        'scales': scales,
        'feature_map': feature_map,
    }

    if __xtrain_evaluation:
        meta['eval_keys'] = eval_keys
        # Report the original observations at their source precision.
        meta['eval_actuals'] = {col: observed.loc[eval_keys, feature_map[symbol][col]].tolist()
                                for col in TARGETS}
        if __xtrain_normalizer == 'minmax':
            # MinMaxScaler uses a unit range for constant or near-constant features.
            meta['minmax_ranges'] = {col: 1 / scaler.scale_[merged.columns.get_loc(f'__target_{col}')]
                                     for col in TARGETS}

    return meta, scaled


def prepare_dataset(
        targets: List[str],
        scaled_df: pd.DataFrame,
        step: int,
        window: int,
        label_keys: List[int],
):
    # ------------------------
    # ------------------------
    X, y = [], []
    max_range = len(scaled_df) - window - step + 1  # Check index bound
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
        y.append(scaled_df[target_cols].iloc[target_idx].values)
        keys['labels'].append(label_key)
        keys['origins'].append(int(scaled_df.index[i + window - 1]))

    # Construct last STEP additional labeless incremental training samples
    X_rest = []
    for i in range(max_range, max_range + step):
        if i + window > len(scaled_df):  # Bound check
            break
        X_rest.append(scaled_df[feature_cols].iloc[i:i + window].values)
        keys['rest_origins'].append(int(scaled_df.index[i + window - 1]))

    # Construct the last window for predicting the target after STEP positions ahead
    X_target = scaled_df.iloc[-window:][feature_cols].values

    return (
        np.array(X, dtype=np.float32),
        np.array(y, dtype=np.float32),
        np.array(X_rest, dtype=np.float32),
        np.expand_dims(X_target.astype(np.float32), axis=0),
        keys
    )
