import importlib
from copy import deepcopy
from math import isfinite
from typing import Dict, Tuple, Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import spt.task.xfunc
from spt.__spt__.model import MODELS as MODEL_POOL
from spt.__spt__.regression._train import __flatten_parameters, __set_seed, __train_epochs, __train_incremental, predict_frozen
from spt.task.cfg import __protocol
from spt.task.regression import MODELS, TARGETS
from spt.task.regression import (
    __xtrain_batch,
    __xtrain_epochs_cold,
    __xtrain_epochs_cold_loss_delta,
    __xtrain_epochs_cold_patience,
    __xtrain_learning_rate,
    __xtrain_loss_function,
    __xtrain_loss_function_param,
    __xtrain_random_round,
    __xtrain_random_seed,
)


def train_candidate(name, seed, train_X, train_y, device):
    criterion = nn.HuberLoss(delta=__xtrain_loss_function_param) if __xtrain_loss_function == 'huber' \
        else nn.MSELoss()
    __set_seed(seed)
    model = MODEL_POOL[name](train_X.shape[2], train_y.shape[1], train_X.shape[1]).to(device)
    loader = DataLoader(TensorDataset(train_X, train_y), batch_size=__xtrain_batch, shuffle=True, pin_memory=True)
    optim = torch.optim.Adam(model.parameters(), lr=__xtrain_learning_rate)
    return __train_epochs(
        model,
        loader,
        criterion,
        optim,
        device,
        epochs=__xtrain_epochs_cold,
        loss_delta=__xtrain_epochs_cold_loss_delta,
        patience=__xtrain_epochs_cold_patience,
    )


def train_target(
        train_X: torch.Tensor,
        train_y: torch.Tensor,
        selection_X: torch.Tensor,
        selection_y: torch.Tensor,
        device: torch.device
) -> Tuple[
    Dict[str, nn.Module],
    Dict[str, str],
    Dict[str, float],
    Dict[str, list],
    Dict[str, list],
    Dict[str, int]
]:
    __xfunc_global = importlib.import_module(f'spt.__xfunc__')
    measure = spt.task.xfunc.__xfunc_global_measure
    if measure == 'r2':
        raise ValueError('Use r2_loss instead of r2 for model selection (lower is better)')
    __xfunc_global_measure = getattr(__xfunc_global, measure, None)
    if not callable(__xfunc_global_measure):
        raise ValueError(f'Unknown regression measure {measure!r}')

    actuals = selection_y.cpu().numpy().tolist()

    best: Dict[str, Dict[str, Any]] = {
        target: {
            'model': None,
            'mse': float('inf'),
            'name': '',
            'pred': [],
            'trial': None
        } for target in TARGETS
    }

    for name in MODELS:
        best_current_model: Dict[str, nn.Module] = {}
        best_current_mse: Dict[str, float] = {dim: float('inf') for dim in TARGETS}
        best_current_preds: Dict[str, list] = {}
        best_current_trials: Dict[str, int] = {}

        for trial in range(__xtrain_random_round):
            seed = None if __xtrain_random_seed is None else __xtrain_random_seed + trial
            model = train_candidate(name, seed, train_X, train_y, device)
            if __protocol == 'static':
                current_preds = predict_frozen(model, selection_X, device)
            else:
                current_preds, _ = __train_incremental(model, train_X, train_y, selection_X, selection_y, device)

            for idx, target in enumerate(TARGETS):
                y_actl = [row[idx] for row in actuals]
                y_pred = [row[idx] for row in current_preds]
                mse = __xfunc_global_measure(y_actl, y_pred)
                if isfinite(mse) and mse < best_current_mse[target]:
                    best_current_mse[target] = mse
                    best_current_model[target] = deepcopy(model)
                    __flatten_parameters(best_current_model[target])
                    best_current_preds[target] = y_pred
                    best_current_trials[target] = trial

        for target in TARGETS:
            mse = best_current_mse[target]
            if mse < best[target]['mse']:
                best[target].update({
                    'model': best_current_model[target],
                    'mse': mse,
                    'name': name,
                    'pred': best_current_preds[target],
                    'trial': best_current_trials[target],
                })

    for target in TARGETS:
        if best[target]['model'] is None:
            raise ValueError(f'No finite model selection score for {target} using {measure!r}')

    models: Dict[str, nn.Module] = {}
    names: Dict[str, str] = {}
    actls: Dict[str, list] = {}
    preds: Dict[str, list] = {}
    trials: Dict[str, int] = {}

    for target in TARGETS:
        info = best[target]
        models[target] = info['model']
        names[target] = info['name']
        preds[target] = info['pred']
        trials[target] = info['trial']
        actls[target] = [float(row[TARGETS.index(target)]) for row in actuals]

    mses: Dict[str, float] = {dim: best[dim]['mse'] for dim in TARGETS}
    return models, names, mses, preds, actls, trials
