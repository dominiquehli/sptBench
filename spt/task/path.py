
import hashlib
import os
import tempfile
from contextlib import contextmanager

from .cfg import SPT_INDEX
from .cfg import __cfg, __mode, __root

label = '' if not __cfg.get('__output_label') else f"_{__cfg['__output_label']}"
layout = 'symbol' if not __cfg.get('__output_layout') else __cfg['__output_layout'].lower()

if not os.path.exists(__root):
    os.makedirs(__root, exist_ok=True)


__fold_dir = ''


@contextmanager
def fold_path(split, multiple):
    global __fold_dir
    previous = __fold_dir
    if multiple:
        __fold_dir = os.path.join(previous, f'round-{split["round"]:04d}', f'fold-{split["fold"]:04d}')
    try:
        yield
    finally:
        __fold_dir = previous


def __index_directory(index):
    if index is None:
        return 'all'
    reserved = {'all', 'con', 'prn', 'aux', 'nul', *(f'com{i}' for i in range(1, 10)),
                *(f'lpt{i}' for i in range(1, 10))}
    if (0 < len(index) <= 240 and index.isascii() and index == index.lower()
            and all(c.isalnum() or c in '-_.' for c in index)
            and not index.startswith('.') and not index.endswith('.') and index.split('.')[0] not in reserved):
        return index
    raw = os.fsencode(index)
    if len(raw) <= 120:
        return '~' + raw.hex()
    return '~h-' + hashlib.sha256(raw).hexdigest()


def __symbol_dir(symbol: str) -> str:
    index = __index_directory(SPT_INDEX)
    if layout == 'date':
        return os.path.join(__root, index, symbol)
    return os.path.join(__root, symbol, index)


@contextmanager
def run_path(symbol):
    global __fold_dir
    root = __symbol_dir(symbol)
    previous = __fold_dir
    try:
        # Keep the original layout on first use and preserve existing results on reruns.
        try:
            os.makedirs(root)
            directory = '.'
        except FileExistsError:
            directory = os.path.basename(tempfile.mkdtemp(prefix='run-', dir=root))
        __fold_dir = '' if directory == '.' else directory
        yield
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=root, delete=False) as f:
            f.write(directory + '\n')
        os.replace(f.name, os.path.join(root, 'current-run.txt'))
    finally:
        __fold_dir = previous


def basepath(symbol: str) -> str:
    base_dir = __symbol_dir(symbol)
    if __fold_dir:
        base_dir = os.path.join(base_dir, __fold_dir)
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
