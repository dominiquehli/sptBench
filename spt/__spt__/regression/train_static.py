import os

from spt.__spt__.model.backend import fit_model, predict_model
from spt.__spt__.regression.io import (
    inverse_predictions, save_errors_to_csv, save_model_checkpoint, save_predictions_to_csv,
)
from spt.dataset import static_refit_data
from spt.__xfunc__.measure import tmae
from spt.task.path import get_model_dir
from spt.task.regression import TARGETS, _INDEX, device, __xtrain_batch, __xtrain_refit, __xtrain_epochs_cold, __xtrain_learning_rate


def finish_static(symbol, meta, tensor_step, winners, selection):
    model_dir = get_model_dir(symbol)
    inverse_predictions(meta, selection)
    phases = [('selection', meta['selection_keys'], meta['selection_actuals'], selection)]
    state = meta
    if __xtrain_refit:
        state, batches = static_refit_data(meta, tensor_step)
    predictions = {}
    for idx, target in enumerate(TARGETS):
        best = winners[target]
        model = best['model']
        batch = tensor_step[best['cluster']][f'w{best["window"]}'][best['tag']]
        if __xtrain_refit:
            batch = batches[best['tag']]
            model = fit_model(best['name'], batch['train_X'], batch['train_y'], best['seed'], device)
            best['model'] = model
        if meta['eval_keys']:
            predictions[target] = predict_model(best['name'], model, batch['eval_X'], device, __xtrain_batch)[:, idx].tolist()
        experiment = dict(best['experiment'], refit=__xtrain_refit, fit_keys=state['fit_keys'])
        save_model_checkpoint(target, 0, best['tag'], model, best['name'], model_dir, best['window'],
                              best['cluster'], state['min_values'], state['max_values'], __xtrain_learning_rate,
                              __xtrain_epochs_cold, 0, best['features'], TARGETS, best['seed'], best['trial'], False,
                              normalizer=state['normalizer'], experiment=experiment)
    if predictions:
        inverse_predictions(state, predictions)
        phases.append(('validation', meta['eval_keys'], meta['eval_actuals'], predictions))
    for phase, keys, actuals, preds in phases:
        save_predictions_to_csv(actuals, preds, os.path.join(model_dir, f'{phase}.csv'), TARGETS, _INDEX, keys)
        errors = {t: tmae(actuals[t], preds[t]) for t in TARGETS}
        save_errors_to_csv(errors, os.path.join(model_dir, f'{phase}_error.csv'), TARGETS)
    return predictions
