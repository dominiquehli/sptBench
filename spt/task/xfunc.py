import importlib
import importlib.util
import os
import sys
from types import ModuleType

from .cfg import __cfg, __domain

__xfunc_domain_adjust = '' if not __cfg.get('__xfunc_domain_adjust') \
    else __cfg['__xfunc_domain_adjust']

__xfunc_domain_dataset_load_data = '' if not __cfg.get('__xfunc_domain_dataset_load_data') \
    else __cfg['__xfunc_domain_dataset_load_data']

__xfunc_domain_dataset_merge_data = '' if not __cfg.get('__xfunc_domain_dataset_merge_data') \
    else __cfg['__xfunc_domain_dataset_merge_data']

__xfunc_domain_dataset_prepare = '' if not __cfg.get('__xfunc_domain_dataset_prepare') \
    else __cfg['__xfunc_domain_dataset_prepare']

__xfunc_domain_output = '' if not __cfg.get('__xfunc_domain_output') \
    else __cfg['__xfunc_domain_output']

__xfunc_domain_plot = '' if not __cfg.get('__xfunc_domain_plot') \
    else __cfg['__xfunc_domain_plot']

__xfunc_global_measure = 'mse' if not __cfg.get('__xfunc_global_measure') \
    else __cfg['__xfunc_global_measure']


__missing = object()


def __lookup(prefix, parts, name):
    for part in ('__xfunc__', *parts):
        prefix = f'{prefix}.{part}'
        if importlib.util.find_spec(prefix) is None:
            return __missing
        module = importlib.import_module(prefix)
    func = getattr(module, name, __missing)
    if func is not __missing and not callable(func):
        raise TypeError(f'{module.__name__}.{name} must be callable')
    return func


def __get_xfunc(parts, name):
    cwd = os.getcwd()
    if os.path.isdir(os.path.join(cwd, '__xfunc__')):
        # A private parent lets Python resolve relative imports without changing sys.path.
        prefix = '_spt_workspace_' + os.fsencode(cwd).hex()
        if prefix not in sys.modules:
            parent = ModuleType(prefix)
            parent.__path__ = [cwd]
            sys.modules.setdefault(prefix, parent)
        func = __lookup(prefix, parts, name)
        if func is not __missing:
            return func

    func = __lookup('spt', parts, name)
    if func is __missing:
        package = '.'.join(('__xfunc__', *parts))
        raise LookupError(f'Function {name!r} not found in local {package} under {cwd} or in spt.{package}')
    return func


def get_domain_xfunc(name):
    return __get_xfunc(('regression', __domain), name)


def get_global_xfunc(name):
    return __get_xfunc((), name)
