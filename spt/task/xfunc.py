import importlib
import importlib.util
import json
import keyword
import os
import sys
from functools import partial
from inspect import signature
from types import ModuleType

from .cfg import __cfg, __domain, __objective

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

__xfunc_global_measure = __cfg.get('__xfunc_global_measure') or ('log_loss' if __objective == 'classification' else 'mse')


__missing = object()


def parse_xfunc(declaration):
    if not isinstance(declaration, str):
        raise ValueError(f'Expected an xfunc declaration, got {declaration!r}')
    name, separator, rest = declaration.partition(':')
    name = name.strip()
    if not name.isidentifier() or keyword.iskeyword(name):
        raise ValueError(f'Invalid xfunc name in {declaration!r}')
    params = {}
    while separator:
        key, equals, rest = rest.partition('=')
        key = key.strip()
        if not equals or not key.isidentifier() or keyword.iskeyword(key) or key in params:
            raise ValueError(f'Invalid or repeated parameter {key!r} in {declaration!r}')
        rest = rest.lstrip()
        if rest.startswith('"'):
            value, end = json.JSONDecoder().raw_decode(rest)
            tail, separator, rest = rest[end:].partition(':')
            if tail.strip():
                raise ValueError(f'Unexpected text after {key!r} in {declaration!r}')
        else:
            raw, separator, rest = rest.partition(':')
            raw = raw.strip()
            if not raw or raw.startswith(('[', '{', "'")) or '=' in raw or '"' in raw:
                raise ValueError(f'Expected a scalar value for {key!r} in {declaration!r}')
            try:
                value = json.loads(raw)
            except json.JSONDecodeError:
                value = raw
        if value == '':
            raise ValueError(f'Empty value for {key!r} in {declaration!r}')
        params[key] = value
    return name, params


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


def __get_xfunc(parts, declaration):
    name, params = parse_xfunc(declaration)
    func = __missing
    cwd = os.getcwd()
    if os.path.isdir(os.path.join(cwd, '__xfunc__')):
        # A private parent lets Python resolve relative imports without changing sys.path.
        prefix = '_spt_workspace_' + os.fsencode(cwd).hex()
        if prefix not in sys.modules:
            parent = ModuleType(prefix)
            parent.__path__ = [cwd]
            sys.modules.setdefault(prefix, parent)
        func = __lookup(prefix, parts, name)
    if func is __missing:
        func = __lookup('spt', parts, name)
    if func is __missing:
        package = '.'.join(('__xfunc__', *parts))
        raise LookupError(f'Function {name!r} not found in local {package} under {cwd} or in spt.{package}')
    if params:
        try:
            sig = signature(func)
        except (TypeError, ValueError):
            pass  # Some extension callables validate keywords only at invocation.
        else:
            sig.bind_partial(**params)
        return partial(func, **params)
    return func


def get_domain_xfunc(name):
    return __get_xfunc(('regression', __domain), name)


def get_global_xfunc(name):
    func = __get_xfunc((), name)
    source = func.func if isinstance(func, partial) else func
    module = getattr(source, '__module__', None)
    if ((__objective == 'classification' and module == 'spt.__xfunc__.measure') or
            (__objective == 'regression' and module == 'spt.__xfunc__.classification')):
        raise ValueError(f'Incompatible {__objective} measure {name!r}')
    return func
