import os
import sys
from datetime import datetime
from typing import Dict

from spt._index import parse_index

SPT = 'Swarm Prediction Tensors'

BENCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
SYMBOLS: Dict[str, str] = {}


if os.getenv('SPT_GPU', 'true').lower() == 'true':
    import torch

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device != 'cuda':
        print()
        print('CUDA not detected')
        print()
        sys.exit(1)

SPT_BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
SPT_MODE = ['basic']
SPT_TASK = os.getenv('SPT_TASK', '')
SPT_TASKS = os.path.join(BENCH, 'spt.tasks')



def __load_task(task_file):
    import json
    with open(task_file, 'r', encoding='utf-8') as f:
        cfg = json.load(f)
    for old_key in ('INDEX', 'KEY'):
        if old_key in cfg:
            cfg.setdefault('_INDEX', cfg.pop(old_key))
    return cfg


def __merge_config(*cfgs):
    cfg = {}
    for d in cfgs:
        cfg.update(d)
    return cfg


if os.path.isfile(SPT_TASK):
    task_file = os.path.abspath(SPT_TASK)
    SPT_TASK = os.path.splitext(os.path.basename(task_file))[0]
else:
    task_file = os.path.join(SPT_TASKS, SPT_TASK if SPT_TASK.endswith('.json') else f'{SPT_TASK}.json')
    if os.path.isabs(SPT_TASK) or not os.path.isfile(task_file):
        sys.exit(f'Task configuration file not found: {SPT_TASK!r} (task directory: {SPT_TASKS})')

__cfg = __load_task(task_file)
__domain = __cfg.get(':domain')
__field = __cfg.get(':field')
__level = __cfg.get(':level')
__mode = __cfg.get(':mode')
if __mode not in SPT_MODE:
    raise ValueError(f'Unsupported mode {__mode!r}: supported modes are {SPT_MODE}')

base_config_file = os.path.join(SPT_TASKS, '__domain__', __domain, __field, f'{__level}.json')
base_config = {}
if os.path.exists(base_config_file):
    base_config = __load_task(base_config_file)
else:
    print(f"Configuration not found: {base_config_file}")
    sys.exit(1)

mode_config_file = os.path.join(SPT_TASKS, '__domain__', __domain, __field, __level, f'{__mode}.json')
mode_config = {}
if os.path.exists(mode_config_file):
    mode_config = __load_task(mode_config_file)

__cfg = __merge_config(base_config, mode_config, __cfg)
__protocol = __cfg.get(':protocol', 'temporal')
if __protocol not in ('temporal', 'static'):
    raise ValueError(f'Unsupported learning protocol {__protocol!r}')
index = os.getenv('SPT_DATE')
SPT_DATE = None if index is None and __protocol == 'static' else parse_index(
    index if index is not None else datetime.now().strftime('%Y%m%d'))
for key in ('__xtrain_samples', '__xtrain_tail', '__xtrain_evaluation'):
    if key in __cfg:
        raise ValueError(f'{key} has been replaced by the split configuration')


__pool = str(os.path.join(BENCH, __cfg[':pool']))
__root = str(os.path.join(BENCH, __cfg[':root']))
__source = __cfg.get(':source')
__threads = None if not __cfg.get(':threads') else __cfg[':threads']


if os.path.exists(os.path.join(SPT_BASE, '_', __domain, f'symbols_{__field}.txt')):
    with open(os.path.join(SPT_BASE, '_', __domain, f'symbols_{__field}.txt'), encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            SYMBOLS[parts[0]] = parts[1]
