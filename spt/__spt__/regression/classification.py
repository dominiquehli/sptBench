import os

import pandas as pd

from spt._classification import decoded_prediction, probability_columns
from spt.__spt__.model.backend import predict_model
from .io import save_model_checkpoint
from spt.task.path import get_model_dir, get_result_dir
from spt.task.regression import (
    CLASSES, TARGETS, _INDEX, device, __xtrain_epochs_cold, __xtrain_epochs_warm, __xtrain_learning_rate,
)
from spt.__xfunc__.classification import classification_scores


def classification_metrics(actual, probabilities, classes):
    if not actual:
        return dict(accuracy=None, balanced_accuracy=None, macro_f1=None, log_loss=None)
    indices = {label: i for i, label in enumerate(classes)}
    y = [indices[label] for label in actual]
    return classification_scores(y, probabilities)


def save_classification_phase(directory, phase, key_name, keys, actual, probabilities, classes, origins=None):
    origin_column = () if origins is None else ('origin',)
    columns = (key_name, *origin_column, 'actual', 'prediction', *probability_columns(classes))
    records = ((label, decoded_prediction(classes, p), *p) for label, p in zip(actual, probabilities, strict=True))
    if origins is None:
        rows = ((key, *record) for key, record in zip(keys, records, strict=True))
    else:
        rows = ((key, origin, *record) for key, origin, record in zip(keys, origins, records, strict=True))
    pd.DataFrame(rows, columns=columns).to_csv(os.path.join(directory, f'{phase}.csv'), index=False)
    metrics = classification_metrics(actual, probabilities, classes)
    pd.DataFrame([metrics]).to_csv(os.path.join(directory, f'{phase}_error.csv'), index=False)


def finish_temporal_classification(symbol, step, meta, tensor_step, winners, selection, validation):
    target = TARGETS[0]
    best = winners[target]
    window = f'w{best["window"]}'
    sample = meta['samples'][f's{step}'][window]
    batch = tensor_step[best['cluster']][window][best['tag']]
    directory = get_model_dir(symbol)
    for phase, prefix, predictions in [('selection', 'selection', selection), ('validation', 'eval', validation)]:
        if predictions:
            save_classification_phase(directory, f'{phase}_s{step}', _INDEX, sample[prefix + '_keys'],
                                      meta[prefix + '_actuals'][target], predictions[target], CLASSES,
                                      sample[prefix + '_origins'])

    probabilities = predict_model(best['name'], best['model'], batch['X_target'], device)[0].tolist()
    row = dict(origin=sample['target_origin'], step=step, prediction=decoded_prediction(CLASSES, probabilities))
    row.update(zip(probability_columns(CLASSES), probabilities, strict=True))
    pd.DataFrame([row]).to_csv(os.path.join(get_result_dir(symbol), f'forecast_s{step}.csv'), index=False)
    save_model_checkpoint(target, step, best['tag'], best['model'], best['name'], directory, best['window'],
                          best['cluster'], meta['min_values'], meta['max_values'], __xtrain_learning_rate,
                          __xtrain_epochs_cold, __xtrain_epochs_warm, best['features'], TARGETS,
                          best['seed'], best['trial'], False, normalizer=meta['normalizer'],
                          experiment=dict(best['experiment'], fit_end=meta['fit_end']))
