# -------------------------------
# Dynamic functions
# -------------------------------

from .cfg import __cfg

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
