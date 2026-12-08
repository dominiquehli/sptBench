import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from multiprocessing import get_context
from time import perf_counter

from threadpoolctl import threadpool_info, threadpool_limits

from spt.__spt__.model.backend import fit_model, predict_model


def __init_worker():
    threadpool_limits(limits=1)
    limits = [(lib['internal_api'], lib['num_threads']) for lib in threadpool_info()]
    print(f'Candidate worker {os.getpid()}: native threads {limits}', flush=True)


def fit_cpu(name, seed, X, y, selection_X, objective='regression', classes=None):
    start = perf_counter()
    model = fit_model(name, X, y, seed, 'cpu', objective, classes)
    seconds = perf_counter() - start
    predictions = predict_model(name, model, selection_X, 'cpu')
    return model, predictions, seconds


def worker_count():
    from spt.task.cfg import __protocol, __threads
    from spt.task.regression import MODELS, MODEL_POOL

    if __protocol != 'static' or not __threads or __threads <= 1:
        return 0
    backends = {MODEL_POOL[name].backend for name in MODELS}
    return __threads - int('torch' in backends) if 'sklearn' in backends else 0


@contextmanager
def candidate_pool(pool=None):
    workers = worker_count()
    if pool is not None or not workers:
        yield pool
        return
    executor = ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'), initializer=__init_worker)
    try:
        yield executor, workers
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


@contextmanager
def ordered_cpu_results(pool, batches):
    if pool is None:
        yield None
        return

    from ._train_target_basic import candidate_trials
    from spt.task.cfg import __objective
    from spt.task.regression import CLASSES, MODELS, MODEL_POOL

    executor, workers = pool
    jobs = ((name, seed, batch) for batch in batches for name in MODELS
            if MODEL_POOL[name].backend == 'sklearn' for trial, seed in candidate_trials(name))
    pending = deque()

    def submit():
        job = next(jobs, None)
        if job is not None:
            name, seed, batch = job
            # Ordinary NumPy payloads avoid sharing tensor storage across processes.
            arrays = (batch[key].detach().cpu().numpy() for key in ('train_X', 'train_y', 'selection_X'))
            pending.append(executor.submit(fit_cpu, name, seed, *arrays, __objective, CLASSES))

    def consume():
        result = pending.popleft().result()
        submit()
        return result

    try:
        for _ in range(2 * workers):
            submit()
        yield consume
    finally:
        for future in pending:
            future.cancel()
        pending.clear()
