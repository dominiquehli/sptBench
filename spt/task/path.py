# -------------------------------
# Path configuration
# -------------------------------

import os

from .cfg import SPT_DATE
from .cfg import __cfg, __mode, __root

label = '' if not __cfg.get('__output_label') else f"_{__cfg['__output_label']}"
layout = 'symbol' if not __cfg.get('__output_layout') else __cfg['__output_layout'].lower()

if not os.path.exists(__root):
    os.makedirs(__root, exist_ok=True)


def basepath(symbol: str) -> str:
    if layout == 'date':
        base_dir = os.path.join(__root, str(SPT_DATE), symbol)
    else:
        base_dir = os.path.join(__root, symbol, str(SPT_DATE))
    if not os.path.exists(base_dir):
        os.makedirs(base_dir, exist_ok=True)
    return str(base_dir)


def get_cluster_file(symbol: str, cluster: str) -> str:
    return os.path.join(basepath(symbol), f'_{cluster}.txt')


def get_dataset_dir(symbol: str) -> str:
    dataset_dir = os.path.join(basepath(symbol), f'datasets{label}')
    if not os.path.exists(dataset_dir):
        os.makedirs(dataset_dir, exist_ok=True)
    return dataset_dir


def get_dataset_data_file(symbol: str) -> str:
    return os.path.join(get_dataset_dir(symbol), f'{symbol}_{__mode}.pt')


def get_dataset_meta_file(symbol: str) -> str:
    return os.path.join(get_dataset_dir(symbol), f'{symbol}_{__mode}.json')


def get_model_dir(symbol: str) -> str:
    model_dir = os.path.join(basepath(symbol), f'models_{__mode}{label}')
    if not os.path.exists(model_dir):
        os.makedirs(model_dir, exist_ok=True)
    return model_dir


def get_result_dir(symbol: str) -> str:
    result_dir = os.path.join(basepath(symbol), f'results_{__mode}{label}')
    if not os.path.exists(result_dir):
        os.makedirs(result_dir, exist_ok=True)
    return result_dir
