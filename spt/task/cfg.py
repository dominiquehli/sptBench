import os
import sys
from datetime import datetime
from typing import Dict

from spt._index import parse_index

# -------------------------------
# SPT: Swarm Prediction Tensors
SPT = 'Swarm Prediction Tensors'
# -------------------------------

# -------------------------------
# Global constants
BENCH = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
SYMBOLS: Dict[str, str] = {}
# -------------------------------

# -------------------------------
# GPU detection
# -------------------------------

if os.getenv('SPT_GPU', 'true').lower() == 'true':
    # PyTorch Device
    import torch

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device != 'cuda':
        print()
        print('CUDA not detected')
        print()
        sys.exit(1)

# -------------------------------
# Internal constants
# -------------------------------
SPT_BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
SPT_DATE = parse_index(os.getenv('SPT_DATE', datetime.now().strftime('%Y%m%d')))
SPT_MODE = ['basic']
SPT_TASK = os.getenv('SPT_TASK', '')
SPT_TASKS = os.path.join(BENCH, 'spt.tasks')


# -------------------------------
# Task configuration
# -------------------------------

def __load_task(task_file):
    import json
    with open(task_file, 'r', encoding='utf-8') as f:
        cfg = json.load(f)
    # Translate legacy files before applying domain, mode and task overrides.
    if 'KEY' in cfg:
        legacy_index = cfg.pop('KEY')
        cfg.setdefault('INDEX', legacy_index)
    return cfg


def __merge_config(*cfgs):
    cfg = {}
    for d in cfgs:
        cfg.update(d)
    return cfg


task_file = os.path.join(SPT_TASKS, f'{SPT_TASK}.json')
if not os.path.exists(task_file):
    print()
    print('Task not found')
    print()
    sys.exit(1)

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

# -------------------------------
# Task properties
# -------------------------------

__pool = str(os.path.join(BENCH, __cfg[':pool']))
__root = str(os.path.join(BENCH, __cfg[':root']))
__source = __cfg[':source']
__threads = None if not __cfg.get(':threads') else __cfg[':threads']

# -------------------------------
# Symbol name mapping
# -------------------------------

if os.path.exists(os.path.join(SPT_BASE, '_', __domain, f'symbols_{__field}.txt')):
    with open(os.path.join(SPT_BASE, '_', __domain, f'symbols_{__field}.txt'), encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split('\t')
            SYMBOLS[parts[0]] = parts[1]
