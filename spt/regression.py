import importlib
import time

import spt.task.path
import spt.task.regression
from spt.__spt__.regression._candidates import candidate_output
from spt.__spt__.regression._parallel import candidate_pool, worker_count


def __flatten(x):
    if isinstance(x, list):
        return ' '.join(map(str, x))
    return str(x)


def info(symbol):
    print(f'MODE = {spt.task.cfg.__mode}')
    print(f'TARGETS = {__flatten(spt.task.regression.TARGETS)}')
    print(f'FEATURES = {__flatten(list(spt.task.regression.FEATURES.keys()))}')
    print(f'STEPS = {__flatten(spt.task.regression.STEPS)}')
    print(f'CLUSTERS = {__flatten(spt.task.regression.CLUSTERS)}')
    print(f'WINDOWS = {__flatten(spt.task.regression.WINDOWS)}')
    print(f'Output: {spt.task.path.basepath(symbol)}')
    print(f'Parameters:')
    print(f'  __xtrain_epochs_cold = {__flatten(spt.task.regression.__xtrain_epochs_cold)}')
    print(f'  __xtrain_epochs_warm = {__flatten(spt.task.regression.__xtrain_epochs_warm)}')
    print(f'  __xtrain_loss_function = {__flatten(spt.task.regression.__xtrain_loss_function)}')
    print(f'  __xtrain_loss_function_param = {__flatten(spt.task.regression.__xtrain_loss_function_param)}')
    print(f'  __xtrain_normalizer = {__flatten(spt.task.regression.__xtrain_normalizer)}')
    print(f'  __xtrain_random_round = {__flatten(spt.task.regression.__xtrain_random_round)}')
    print(f'  __xtrain_random_seed = {__flatten(spt.task.regression.__xtrain_random_seed)}')
    print(f'  __xtrain_pseudo_label = {__flatten(spt.task.regression.__xtrain_pseudo_label)}')
    print(f'  Learning protocol = {spt.task.cfg.__protocol}')
    print(f'  Split = {spt.task.regression.__xtrain_split}')
    workers = worker_count()
    if workers:
        print(f'CPU candidate worker limit: {workers}')
        return
    threads = len(spt.task.regression.CLUSTERS) if len(spt.task.regression.CLUSTERS) > 1 \
        else len(spt.task.regression.WINDOWS)
    if spt.task.cfg.__threads:
        threads = min(len(spt.task.regression.CLUSTERS) * len(spt.task.regression.WINDOWS), spt.task.cfg.__threads)
    print(f'Threads: {1 if spt.task.regression.__xtrain_random_seed is not None else threads}')


def regress(symbol: str, pool=None):
    __train_module = importlib.import_module(f'spt.__spt__.regression.train_{spt.task.cfg.__mode}')
    __train_module = getattr(__train_module, f'train_{spt.task.cfg.__mode}')

    results = []
    with candidate_pool(pool) as active_pool, candidate_output(symbol) as allocate:
        for step in spt.task.regression.STEPS:
            print(f'-> {symbol}: {spt.task.cfg.__mode.lower()} model training (step={step}) ...')
            start_time = time.time()
            results.extend(__train_module(symbol, step, allocate, active_pool) or [])
            elapsed = time.time() - start_time
            print(f'=> {symbol}: {spt.task.cfg.__mode.lower()} model training done (step={step}) in {elapsed:.2f} seconds')
    return results
