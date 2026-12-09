import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

from spt.__spt__.train.io import save_errors_to_csv, save_model_checkpoint, save_predictions_to_csv
from spt.task.cfg import __mode
from spt.task.path import get_model_dir, get_result_dir
from spt.task.train import _INDEX, TARGETS
from spt.task.train import __xtrain_epochs_cold, __xtrain_epochs_warm, __xtrain_learning_rate


def __report_error(actuals, predictions):
    actuals = np.asarray(actuals, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    errors = np.abs(actuals - predictions)
    k = int(len(errors) * 0.05)
    if k:
        errors = np.sort(errors)[k:-k]
    return float(np.mean(errors))


def output_point_predictions(symbol, meta, step, global_actls, global_best_preds, global_best_models,
                             global_best_final_preds, eval_actls=None, eval_preds=None):
    model_dir = get_model_dir(symbol)
    prefix = f'{symbol}_p{step}'
    phases = [('m', 'error', meta['selection_keys'], global_actls, global_best_preds)]
    if eval_preds is not None:
        phases.append(('eval', 'eval_error', meta['eval_keys'], eval_actls, eval_preds))

    for phase, metric, keys, actuals, predictions in phases:
        csv_path = os.path.join(model_dir, f'{prefix}_{phase}_{__mode}.csv')
        save_predictions_to_csv(actuals, predictions, csv_path, TARGETS, key=_INDEX, keys=keys)
        errors = {t: __report_error(actuals[t], predictions[t]) for t in TARGETS}
        save_errors_to_csv(errors, os.path.join(model_dir, f'{prefix}_{metric}_{__mode}.csv'), TARGETS)
        for target in TARGETS:
            fig, ax = plt.subplots()
            ax.plot(keys, actuals[target], label='Observed')
            ax.plot(keys, predictions[target], label='Predicted')
            ax.set(xlabel=_INDEX, ylabel=target, title='Warm selection' if phase == 'm' else 'Independent evaluation')
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(model_dir, f'{prefix}_{target}_{phase}_{__mode}.png'))
            plt.close(fig)

    for target, best in global_best_models.items():
        save_model_checkpoint(target, step, best['tag'], best['model'], best['name'], model_dir,
                              window=best['window'], cluster=best['cluster'], min_values=meta['min_values'],
                              max_values=meta['max_values'], lr=__xtrain_learning_rate, epochs=__xtrain_epochs_cold,
                              epochs_retrain=__xtrain_epochs_warm, features=best['features'], targets=TARGETS,
                              seed=best['seed'], trial=best['trial'], pseudo_label=best['pseudo_label'],
                              normalizer=meta['normalizer'], experiment=best['experiment'])
    final = {t: global_best_final_preds[t][0] for t in TARGETS}
    print(f'{symbol} point {meta["end"]} +{step}', final)
    csv_path = os.path.join(get_result_dir(symbol), f'{prefix}_p_{__mode}.csv')
    pd.DataFrame([{_INDEX: meta['end'], **final}]).to_csv(csv_path, mode='a', index=False,
                                                         header=not os.path.exists(csv_path))
