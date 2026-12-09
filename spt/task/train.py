
import os

import torch

from spt.__spt__.model.pool import DEFAULT_MODELS, MODEL_POOLS
from .cfg import __cfg, __mode, __objective, __protocol


def __method_name(key, choices):
    value = __cfg.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or value.lower() not in choices:
        raise ValueError(f'Invalid {key}={value!r}. Expected one of {", ".join(choices)} or null.')
    return value.lower()


__xtrain_batch = None if not __cfg.get('__xtrain_batch') \
    else __cfg['__xtrain_batch']

__xtrain_epochs_cold = None if not __cfg.get('__xtrain_epochs_cold') \
    else __cfg['__xtrain_epochs_cold']

__xtrain_epochs_cold_loss_delta = None if not __cfg.get('__xtrain_epochs_cold_loss_delta') \
    else __cfg['__xtrain_epochs_cold_loss_delta']

__xtrain_epochs_cold_patience = None if not __cfg.get('__xtrain_epochs_cold_patience') \
    else __cfg['__xtrain_epochs_cold_patience']

__xtrain_epochs_warm = None if not __cfg.get('__xtrain_epochs_warm') \
    else __cfg['__xtrain_epochs_warm']

__xtrain_epochs_warm_loss_delta = None if not __cfg.get('__xtrain_epochs_warm_loss_delta') \
    else __cfg['__xtrain_epochs_warm_loss_delta']

__xtrain_epochs_warm_patience = None if not __cfg.get('__xtrain_epochs_warm_patience') \
    else __cfg['__xtrain_epochs_warm_patience']

__xtrain_learning_rate = None if not __cfg.get('__xtrain_learning_rate') \
    else __cfg['__xtrain_learning_rate']

if __objective == 'classification':
    __xtrain_loss_function = __method_name('__xtrain_loss_function', ('cross_entropy',)) or 'cross_entropy'
else:
    __xtrain_loss_function = __method_name('__xtrain_loss_function', ('mse', 'huber'))

__xtrain_loss_function_param = None if not __cfg.get('__xtrain_loss_function_param') \
    else __cfg['__xtrain_loss_function_param']

__xtrain_normalizer = __method_name('__xtrain_normalizer', ('default', 'standard', 'minmax', 'log1p', 'disable'))

__xtrain_random_round = None if not __cfg.get('__xtrain_random_round') \
    else __cfg['__xtrain_random_round']

__xtrain_random_seed = __cfg.get('__xtrain_random_seed', 24)

__xtrain_pseudo_label = __cfg.get('__xtrain_pseudo_label', __protocol == 'temporal' and __objective == 'regression')

__xtrain_split = {key.removeprefix('__xtrain_split_'): value for key, value in __cfg.items()
                  if key.startswith('__xtrain_split_')}
__xtrain_refit = __cfg.get('__xtrain_refit', False)
__xtrain_save_candidates = __cfg.get('__xtrain_save_candidates', False)

MODEL_POOL = MODEL_POOLS[__objective]
MODELS = __cfg.get('MODELS', DEFAULT_MODELS if __objective == 'regression' else None)
if not isinstance(MODELS, list) or not MODELS or any(not isinstance(m, str) or m not in MODEL_POOL for m in MODELS):
    raise ValueError(f'MODELS must be a non-empty list of registered names from {list(MODEL_POOL)}')
if len(set(MODELS)) != len(MODELS):
    raise ValueError('Duplicate names in MODELS')

for name in MODELS:
    if __protocol not in MODEL_POOL[name].protocols:
        raise ValueError(f'Model {name!r} does not support protocol {__protocol!r}')

device = torch.device('cpu')
if any(MODEL_POOL[name].backend == 'torch' for name in MODELS):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type != 'cuda' and os.getenv('SPT_GPU', 'true').lower() == 'true':
        raise SystemExit('CUDA not detected')

CLUSTERS = None if not __cfg.get('CLUSTERS') else __cfg['CLUSTERS']
FEATURES = None if not __cfg.get('FEATURES') else __cfg['FEATURES']
FEATURES_ALL = None if not __cfg.get('FEATURES_ALL') else __cfg['FEATURES_ALL']
FEATURES_FFILL = None if not __cfg.get('FEATURES_FFILL') else __cfg['FEATURES_FFILL']
FEATURES_ZFILL = None if not __cfg.get('FEATURES_ZFILL') else __cfg['FEATURES_ZFILL']
INTERVAL = None if not __cfg.get('INTERVAL') else __cfg['INTERVAL']
_INDEX = __cfg.get('_INDEX', 'Key')
STEPS = None if not __cfg.get('STEPS') else __cfg['STEPS']
TARGETS = None if not __cfg.get('TARGETS') else __cfg['TARGETS']
WINDOWS = None if not __cfg.get('WINDOWS') else __cfg['WINDOWS']



def __check_features():
    if not isinstance(_INDEX, str) or not _INDEX.strip():
        raise ValueError('_INDEX must be a non-empty column name')
    if not isinstance(FEATURES_ALL, list) or not FEATURES_ALL:
        raise ValueError('FEATURES_ALL must be a non-empty list')
    if any(not isinstance(feature, str) or not feature for feature in FEATURES_ALL):
        raise ValueError('Invalid feature name found in FEATURES_ALL')
    if len(set(FEATURES_ALL)) != len(FEATURES_ALL):
        raise ValueError('Duplicate features found in FEATURES_ALL')
    if not isinstance(TARGETS, list) or not TARGETS:
        raise ValueError('TARGETS must be a non-empty list')
    if any(not isinstance(target, str) or not target for target in TARGETS):
        raise ValueError('Invalid target name found in TARGETS')
    if len(set(TARGETS)) != len(TARGETS):
        raise ValueError('Duplicate targets found in TARGETS')
    if not isinstance(FEATURES, dict) or not FEATURES:
        raise ValueError('FEATURES must be a non-empty dictionary')

    for target in TARGETS:
        if target not in FEATURES_ALL:
            raise ValueError(f'Target {target!r} is not defined in FEATURES_ALL')

    for label, features in FEATURES.items():
        if not label:
            raise ValueError('Empty feature schema name')
        if not isinstance(features, list) or not features:
            raise ValueError(f'FEATURES[{label!r}] must be a non-empty list')
        if any(not isinstance(feature, str) or not feature for feature in features):
            raise ValueError(f'Invalid feature name found in schema {label!r}')
        if len(set(features)) != len(features):
            raise ValueError(f'Duplicate features found in schema {label!r}')
        for feature in features:
            if (__protocol == 'static' or __objective == 'classification') and feature in TARGETS:
                raise ValueError(f'Input schema {label!r} contains target {feature!r}')
            if feature not in FEATURES_ALL:
                raise ValueError(f'Feature {feature!r} in schema {label!r} is not defined in FEATURES_ALL')
        if ':' in label:
            raise ValueError(f'Single-target schema {label!r} is not supported in {__mode} mode')


__check_features()
SCHEMA_FEATURES = list(dict.fromkeys(feature for features in FEATURES.values() for feature in features))
CLASSES = __cfg.get('CLASSES') if __objective == 'classification' else None
if __objective == 'classification':
    if len(TARGETS) != 1:
        raise ValueError('Classification requires exactly one target')
    if not isinstance(CLASSES, list) or len(CLASSES) < 2 or any(type(c) is not int for c in CLASSES):
        raise ValueError('CLASSES must contain at least two integer labels')
    if len(set(CLASSES)) != len(CLASSES):
        raise ValueError('Duplicate labels in CLASSES')


def __check_samples():
    if type(__xtrain_save_candidates) is not bool:
        raise ValueError('__xtrain_save_candidates must be a boolean')
    if type(__xtrain_pseudo_label) is not bool:
        raise ValueError('__xtrain_pseudo_label must be a boolean')
    if __objective == 'classification' and __protocol == 'temporal' and __xtrain_pseudo_label:
        raise ValueError('Temporal classification does not support pseudo-label training')
    if type(__xtrain_random_round) is not int or __xtrain_random_round <= 0:
        raise ValueError('__xtrain_random_round must be a positive integer')
    if __xtrain_random_seed is not None:
        if type(__xtrain_random_seed) is not int or not 0 <= __xtrain_random_seed < (1 << 63):
            raise ValueError('__xtrain_random_seed must be a non-negative int64 integer or null')
        if __xtrain_random_seed + __xtrain_random_round - 1 >= (1 << 63):
            raise ValueError('Random seed exceeds int64 range')
    if type(__xtrain_refit) is not bool or (__xtrain_refit and __protocol != 'static'):
        raise ValueError('__xtrain_refit must be boolean and is only supported for static learning')
    if __xtrain_refit and __xtrain_random_seed is None:
        raise ValueError('Refit requires a fixed model seed')
    if __protocol == 'static':
        if WINDOWS != [1] or STEPS != [0] or CLUSTERS != [0] or any(
                type(v) is not int for v in WINDOWS + STEPS + CLUSTERS):
            raise ValueError('Static learning requires WINDOWS=[1], STEPS=[0], CLUSTERS=[0]')
    else:
        for name, values in [('STEPS', STEPS), ('WINDOWS', WINDOWS)]:
            if not isinstance(values, list) or not values or any(type(v) is not int or v <= 0 for v in values):
                raise ValueError(f'{name} must be a non-empty list of positive integers')
            if len(set(values)) != len(values):
                raise ValueError(f'Duplicate values found in {name}')
        if __xtrain_split.get('type') == 'rolling' and STEPS != [1]:
            raise ValueError('Temporal rolling requires STEPS = [1]')
    for name, features in [('FEATURES_FFILL', FEATURES_FFILL), ('FEATURES_ZFILL', FEATURES_ZFILL)]:
        if features is not None and (not isinstance(features, list) or any(not isinstance(f, str) for f in features)):
            raise ValueError(f'{name} must be a list of feature names')
    overlap = set(FEATURES_FFILL or []) & set(FEATURES_ZFILL or [])
    if overlap:
        raise ValueError(f'Conflicting fill policies for features {sorted(overlap)}')


__check_samples()
