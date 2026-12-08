import json
from contextlib import contextmanager
from itertools import repeat
from concurrent.futures import ThreadPoolExecutor

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from spt.task import xfunc
from spt.__spt__.regression._train import __flatten_parameters, __set_seed, __train_epochs, __train_incremental
from spt.__spt__.regression._train_target_basic import train_target
from spt.__xfunc__.measure import tmae
from ._candidates import candidate_output, candidate_writer
from ._parallel import candidate_pool, ordered_cpu_results
from .classification import classification_metrics, finish_temporal_classification
from .io import inverse_predictions
from spt.task.cfg import (
    __mode,
    __protocol,
    __threads,
)
from spt.task.path import (
    get_dataset_data_file,
    get_dataset_meta_file,
)
from spt.task.regression import CLASSES, CLUSTERS, FEATURES, TARGETS, WINDOWS, device
from spt.task.regression import (
    __xtrain_batch,
    __xtrain_epochs_warm,
    __xtrain_epochs_warm_loss_delta,
    __xtrain_epochs_warm_patience,
    __xtrain_learning_rate,
    __xtrain_loss_function,
    __xtrain_loss_function_param,
    __xtrain_random_seed,
    __xtrain_pseudo_label,
)


def __process_cluster_window(args, shard=None, consume_cpu=None):
    symbol, step, cluster, window, tag, meta, tensor_step = args
    print(f'    --> {symbol}: step={step} cluster={cluster} window={window} tag={tag}')


    tensor_data = tensor_step[cluster][f'w{window}'][tag]

    train_X = tensor_data['train_X']
    train_y = tensor_data['train_y']
    selection_X = tensor_data['selection_X']
    selection_y = tensor_data['selection_y']

    with candidate_writer(shard, step, cluster, window, tag, meta) as record:
        best_models, best_names, best_scores, best_preds, _, best_trials = train_target(
            train_X, train_y, selection_X, selection_y, device, record, consume_cpu
        )

    for target in TARGETS:
        print(f'    --> {symbol}: '
              f'target={target} step={step} window={window} cluster={cluster} tag={tag} '
              f'model={best_names[target]} measure={best_scores[target]} trial={best_trials[target]} <--')

    return (
        cluster,
        window,
        tag,
        best_models,
        best_names,
        best_scores,
        best_preds,
        best_trials
    )


@contextmanager
def __schema_results(tasks, shards, pool):
    if pool is not None:
        batches = (data[c][f'w{w}'][tag] for _, _, c, w, tag, _, data in tasks)
        with ordered_cpu_results(pool, batches) as consume:
            yield map(__process_cluster_window, tasks, shards, repeat(consume))
    elif __xtrain_random_seed is not None:
        yield map(__process_cluster_window, tasks, shards)
    else:
        if len(CLUSTERS) > 1:
            threads = len(CLUSTERS) if not __threads else min(len(CLUSTERS) * len(WINDOWS), __threads)
        else:
            threads = len(WINDOWS) if not __threads else min(len(CLUSTERS) * len(WINDOWS), __threads)
        with ThreadPoolExecutor(max_workers=threads) as executor:
            yield executor.map(__process_cluster_window, tasks, shards)


def train_basic(symbol: str, step: int, allocate=None, pool=None):
    meta = json.load(open(get_dataset_meta_file(symbol), 'r', encoding='utf-8'))
    tensor_step = torch.load(get_dataset_data_file(symbol))[__mode][f's{step}']

    global_best_models = {target: {
        'cluster': '',
        'model': None,
        'score': float('inf'),
        'name': '',
        'tag': '',
        'window': 0,
    } for target in TARGETS}

    global_best_preds = {target: [] for target in TARGETS}

    tasks = [(symbol, step, c, w, tag, meta, tensor_step)
             for c in CLUSTERS for w in WINDOWS for tag in FEATURES]
    with candidate_output(symbol, allocate) as new_shard, candidate_pool(pool) as active_pool:
        shards = [new_shard() for _ in tasks] if new_shard is not None else repeat(None)
        with __schema_results(tasks, shards, active_pool) as results:
            for (cluster, window, tag, best_models, best_names, best_scores, best_preds, best_trials) in results:
                for target in TARGETS:
                    score = best_scores[target]
                    if score < global_best_models[target]['score']:
                        trial = best_trials[target]
                        seed = None if __xtrain_random_seed is None else __xtrain_random_seed + trial
                        global_best_models[target] = {
                            'cluster': cluster,
                            'model': best_models[target],
                            'score': score,
                            'name': best_names[target],
                            'tag': tag,
                            'window': window,
                            'features': meta['features'][str(cluster)][tag],
                            'trial': trial,
                            'seed': seed,
                            'pseudo_label': __protocol == 'temporal' and __xtrain_pseudo_label,
                        }
                        global_best_preds[target] = best_preds[target]
                del best_models, best_preds

    for best in global_best_models.values():
        best['experiment'] = {key: meta['split'][key] for key in ('protocol', 'type', 'round', 'fold', 'split_seed')}
        best['experiment'].update(selection_score=best['score'], measure=xfunc.__xfunc_global_measure)

    if __protocol == 'static':
        from .train_static import finish_static
        predictions = finish_static(symbol, meta, tensor_step, global_best_models, global_best_preds)
    else:
        predictions = __temporal(symbol, step, meta, tensor_step, global_best_models, global_best_preds)
    rows = []
    for target, best in global_best_models.items():
        row = dict(best['experiment'], target=target, step=step, model=best['name'], cluster=best['cluster'],
                   window=best['window'], schema=best['tag'], trial=best['trial'], model_seed=best['seed'],
                   validation_count=len(meta['eval_keys']))
        if CLASSES is not None:
            metrics = classification_metrics(meta['eval_actuals'][target], predictions.get(target, []), CLASSES)
            row.update({f'validation_{name}': value for name, value in metrics.items()})
        else:
            row['validation_tmae'] = tmae(meta['eval_actuals'][target], predictions[target]) if predictions else None
        rows.append(row)
    return rows


def __temporal(symbol, step, meta, tensor_step, global_best_models, global_best_preds):
    global_best_target_preds = {target: [] for target in TARGETS}
    criterion = nn.HuberLoss(delta=__xtrain_loss_function_param) if __xtrain_loss_function == 'huber' \
        else nn.MSELoss()

    eval_preds = {}
    if meta['eval_keys']:
        for idx, target in enumerate(TARGETS):
            best = global_best_models[target]
            tensor_data = tensor_step[best['cluster']][f"w{best['window']}"][best['tag']]
            __set_seed(best['seed'])
            history_y = torch.cat((tensor_data['train_y'], tensor_data['selection_y']))
            eval_y = tensor_data['eval_y']
            if CLASSES is None:
                history_y, eval_y = history_y.float(), eval_y.float()
            preds, _ = __train_incremental(
                best['model'],
                torch.cat((tensor_data['train_X'], tensor_data['selection_X'])).float(),
                history_y,
                tensor_data['eval_X'].float(), eval_y, device
            )
            eval_preds[target] = preds if CLASSES is not None else [row[idx] for row in preds]

    if CLASSES is not None:
        finish_temporal_classification(symbol, step, meta, tensor_step, global_best_models, global_best_preds, eval_preds)
        return eval_preds

    for target in TARGETS:
        best = global_best_models[target]
        cluster = best['cluster']
        window = best['window']
        tag = best['tag']
        model = best['model']
        __set_seed(best['seed'])
        model.to(device)

        tensor_data = tensor_step[cluster][f'w{window}'][tag]

        if __xtrain_pseudo_label:
            train_X = tensor_data['train_X'].float()
            train_y = tensor_data['train_y'].float()
            selection_X = tensor_data['selection_X'].float()
            selection_y = tensor_data['selection_y'].float()
            X_rest = tensor_data['X_rest'].float()

            X_hist = list(train_X) + list(selection_X)
            y_hist = list(train_y) + list(selection_y)
            if meta['eval_keys']:
                X_hist.extend(tensor_data['eval_X'].float())
                y_hist.extend(tensor_data['eval_y'].float())

            for i in range(len(X_rest)):
                X_rest_i = X_rest[i].clone().detach().float()
                model.eval()
                __flatten_parameters(model)
                with torch.no_grad():
                    y_rest_i = model(X_rest_i.unsqueeze(0).to(device)).cpu().view(-1)

                X_hist.append(X_rest_i)
                y_hist.append(y_rest_i)

                loader = DataLoader(
                    TensorDataset(torch.stack(X_hist), torch.stack(y_hist)),
                    batch_size=__xtrain_batch,
                    shuffle=True
                )

                optim = torch.optim.Adam(model.parameters(), lr=__xtrain_learning_rate)
                model = __train_epochs(
                    model,
                    loader,
                    criterion,
                    optim,
                    device,
                    epochs=__xtrain_epochs_warm,
                    loss_delta=__xtrain_epochs_warm_loss_delta,
                    patience=__xtrain_epochs_warm_patience,
                )

        X_target = tensor_data['X_target'].float()
        X_target_tensor = X_target.clone().detach().float().to(device)

        model.eval()
        __flatten_parameters(model)
        with torch.no_grad():
            global_best_target_preds[target] = [
                float(model(X_target_tensor).cpu().numpy()[0][TARGETS.index(target)])
            ]

    outputs = [global_best_preds, global_best_target_preds]
    evaluation = {}
    if meta['eval_keys']:
        outputs.append(eval_preds)
        evaluation = {'eval_actls': meta['eval_actuals'], 'eval_preds': eval_preds}
    for values in outputs:
        inverse_predictions(meta, values)
    global_actls = meta['selection_actuals']

    __xfunc_domain_output = xfunc.get_domain_xfunc(xfunc.__xfunc_domain_output)

    __xfunc_domain_output(
        symbol,
        meta,
        step,
        global_actls,
        global_best_preds,
        {t: dict(best, mse=best['score']) for t, best in global_best_models.items()},
        global_best_target_preds,
        **evaluation,
    )
    return eval_preds
