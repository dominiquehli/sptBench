from math import isfinite
from time import perf_counter
from typing import Dict, Tuple, Any

import numpy as np
import torch

from spt.task import xfunc
from spt.__spt__.model.backend import copy_model, fit_model, predict_model
from spt.__spt__.regression._train import __train_incremental, train_candidate
from spt.task.cfg import __objective, __protocol
from spt.task.regression import CLASSES, MODEL_POOL, MODELS, TARGETS
from spt.task.regression import (
    __xtrain_batch,
    __xtrain_random_round,
    __xtrain_random_seed,
)


def candidate_trials(name):
    rounds = __xtrain_random_round if MODEL_POOL[name].stochastic else 1
    for trial in range(rounds):
        yield trial, None if __xtrain_random_seed is None else __xtrain_random_seed + trial


def train_target(
        train_X: torch.Tensor,
        train_y: torch.Tensor,
        selection_X: torch.Tensor,
        selection_y: torch.Tensor,
        device: torch.device,
        record_candidate=None,
        consume_cpu=None
) -> Tuple[
    Dict[str, object],
    Dict[str, str],
    Dict[str, float],
    Dict[str, list],
    Dict[str, list],
    Dict[str, int]
]:
    measure = xfunc.__xfunc_global_measure
    if __objective == 'regression' and xfunc.parse_xfunc(measure)[0] == 'r2':
        raise ValueError('Use r2_loss instead of r2 for model selection (lower is better)')
    __xfunc_global_measure = xfunc.get_global_xfunc(measure)

    if __protocol == 'temporal' and __objective == 'regression':
        # The incremental trainer consumes the original neural-network tensor precision.
        train_X, train_y = train_X.float(), train_y.float()
        selection_X, selection_y = selection_X.float(), selection_y.float()
    actuals = selection_y.cpu().numpy().tolist()

    best: Dict[str, Dict[str, Any]] = {
        target: {
            'model': None,
            'score': float('inf'),
            'name': '',
            'pred': [],
            'trial': None
        } for target in TARGETS
    }

    for name in MODELS:
        best_current_model: Dict[str, object] = {}
        best_current_score: Dict[str, float] = {dim: float('inf') for dim in TARGETS}
        best_current_preds: Dict[str, list] = {}
        best_current_trials: Dict[str, int] = {}

        for trial, seed in candidate_trials(name):
            if consume_cpu is not None and MODEL_POOL[name].backend == 'sklearn':
                model, predictions, fit_seconds = consume_cpu()
                current_preds = predictions.tolist()
            else:
                if record_candidate is not None:
                    start = perf_counter()
                model = fit_model(name, train_X, train_y, seed, device, __objective, CLASSES)
                if record_candidate is not None:
                    fit_seconds = perf_counter() - start
                if __protocol == 'static':
                    current_preds = predict_model(name, model, selection_X, device, __xtrain_batch).tolist()
                else:
                    current_preds, _ = __train_incremental(model, train_X, train_y, selection_X, selection_y, device)

            if record_candidate is not None:
                record_target = record_candidate(name, trial, seed, measure, fit_seconds, actuals, current_preds)
            for idx, target in enumerate(TARGETS):
                y_actl = [row[idx] for row in actuals]
                if __objective == 'classification':
                    y_pred = current_preds
                    score = __xfunc_global_measure(np.asarray(y_actl), np.asarray(y_pred))
                else:
                    y_pred = [row[idx] for row in current_preds]
                    score = __xfunc_global_measure(y_actl, y_pred)
                if record_candidate is not None:
                    record_target(idx, target, score)
                if isfinite(score) and score < best_current_score[target]:
                    best_current_score[target] = score
                    best_current_model[target] = copy_model(name, model)
                    best_current_preds[target] = y_pred
                    best_current_trials[target] = trial
            del model, current_preds

        for target in TARGETS:
            score = best_current_score[target]
            if score < best[target]['score']:
                best[target].update({
                    'model': best_current_model[target],
                    'score': score,
                    'name': name,
                    'pred': best_current_preds[target],
                    'trial': best_current_trials[target],
                })

    for target in TARGETS:
        if best[target]['model'] is None:
            raise ValueError(f'No finite model selection score for {target} using {measure!r}')

    models: Dict[str, object] = {}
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
        actls[target] = [row[TARGETS.index(target)] for row in actuals]

    scores: Dict[str, float] = {dim: best[dim]['score'] for dim in TARGETS}
    return models, names, scores, preds, actls, trials
