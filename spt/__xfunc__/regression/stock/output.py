import importlib
import os

import pandas as pd

import spt
import spt.task.xfunc
from spt.__spt__.regression.io import save_model_checkpoint, save_predictions_to_csv, save_errors_to_csv
from spt.__xfunc__.measure import tmae, tmae_percent
from spt.task.cfg import (
    __domain,
    __mode,
)
from spt.task.path import (
    get_model_dir,
    get_result_dir,
)
from spt.task.regression import TARGETS
from spt.task.regression import (
    __xtrain_epochs_cold,
    __xtrain_epochs_warm,
    __xtrain_learning_rate,
)


def output_day_predictions(
        symbol,
        meta,
        step,
        global_actls,
        global_best_preds,
        global_best_models,
        global_best_final_preds,
        eval_actls=None,
        eval_preds=None,
) -> None:
    # ------------------------
    # ------------------------
    __xfunc_domain = importlib.import_module(f'spt.__xfunc__.regression.{__domain}')
    __xfunc_domain_adjust = None if not spt.task.xfunc.__xfunc_domain_adjust \
        else getattr(__xfunc_domain, spt.task.xfunc.__xfunc_domain_adjust)
    __xfunc_domain_plot = getattr(__xfunc_domain, spt.task.xfunc.__xfunc_domain_plot)
    __xfunc_domain_plot_recovery = getattr(__xfunc_domain, f'{spt.task.xfunc.__xfunc_domain_plot}_recovery')

    end = meta['end']
    keys = meta['keys']
    max_values = meta['max_values']
    min_values = meta['min_values']

    model_dir = get_model_dir(symbol)

    # Verification and adjustment of OCHL values
    adjusted_records = []
    mse = {target: global_best_models[target]['mse'] for target in TARGETS}
    for i in range(len(keys)):
        actl = {target: global_actls[target][i] for target in TARGETS}
        pred = {target: global_best_preds[target][i] for target in TARGETS}
        adjusted_record, adjusted_tags = {}, ''
        if __xfunc_domain_adjust:
            adjusted_record, adjusted_tags = __xfunc_domain_adjust(pred.copy(), mse)
        else:
            adjusted_record = pred.copy()
        for target, value in adjusted_record.items():
            global_best_preds[target][i] = value
        if adjusted_tags:
            adjusted_record_entry = {
                'Key': keys[i],
                'Adjusted': adjusted_tags,
            }
            for target in adjusted_record.keys():
                adjusted_record_entry[f'{target}Actual'] = actl[target]
                adjusted_record_entry[f'{target}Adjusted'] = adjusted_record[target]
                adjusted_record_entry[f'{target}Predicted'] = pred[target]
                adjusted_record_entry[f'{target}MSE'] = mse[target]
            adjusted_records.append(adjusted_record_entry)
    adjusted_file = os.path.join(model_dir, f'{symbol}_d{step}_a_{__mode}.csv')
    if len(adjusted_records):
        df_adjusted = pd.DataFrame(adjusted_records)
        df_adjusted.to_csv(adjusted_file, index=False)
    elif os.path.exists(adjusted_file):
        os.remove(adjusted_file)

    # Save the plots of the best models
    target_tmae = {}
    for target in TARGETS:
        cluster = global_best_models[target]['cluster']
        pred_tmae = tmae(global_actls[target], global_best_preds[target])
        target_tmae[target] = pred_tmae
        tag = global_best_models[target]['tag']
        window = global_best_models[target]['window']
        if '_-' not in target:
            pred_tmae_pct = tmae_percent(global_actls[target], global_best_preds[target])
            plot_file = os.path.join(
                model_dir, f'_{target}_d{step}_{tag.lower()}_w{window}_{cluster}_{__mode}.png'
            )
            __xfunc_domain_plot(
                keys,
                global_actls[target],
                global_best_preds[target],
                title=f'{target} Price (Mean Error: {pred_tmae:.2f} <=> {pred_tmae_pct:.2f}%)',
                ylabel='Price',
                path=plot_file
            )
            plot_recovery_file = os.path.join(
                model_dir, f'_{target}_d{step}_{tag.lower()}_w{window}_{cluster}_{__mode}_recovery.png'
            )
            __xfunc_domain_plot_recovery(
                keys,
                global_actls[target],
                global_best_preds[target],
                title=f'{target} Prediction Error (Price: {pred_tmae:.2f} <=> {pred_tmae_pct:.2f}%)',
                ylabel='Error (%)',
                path=plot_recovery_file
            )
        else:
            left, right = target.split('_-')
            if right.startswith('>_') or right.startswith('_'):
                right = right.split('_')[1]
            plot_file = os.path.join(
                model_dir, f'_Gap{left}Next{right}_d{step}_{tag.lower()}_w{window}_{cluster}_{__mode}.png'
            )
            __xfunc_domain_plot(
                keys,
                [x * 100 for x in global_actls[target]],
                [x * 100 for x in global_best_preds[target]],
                title=f'{left} -> {right} Change (Mean Error: {pred_tmae * 100:.2f}%)',
                ylabel='Change (%)',
                path=plot_file
            )

    # Save the best model
    for target, best in global_best_models.items():
        save_model_checkpoint(
            target,
            step,
            best['tag'],
            best['model'],
            best['name'],
            model_dir,
            window=best['window'],
            cluster=best['cluster'],
            max_values=max_values,
            min_values=min_values,
            lr=__xtrain_learning_rate,
            epochs=__xtrain_epochs_cold,
            epochs_retrain=__xtrain_epochs_warm,
            features=best['features'],
            targets=TARGETS,
            seed=best['seed'],
            trial=best['trial'],
            pseudo_label=best.get('pseudo_label')
        )

    # Save the best prediction and real values to CSV
    if global_best_preds:
        csv_file = os.path.join(model_dir, f'{symbol}_d{step}_m_{__mode}.csv')
        save_predictions_to_csv(global_actls, global_best_preds, csv_file, TARGETS, key='Day', keys=keys)

    # Independently score evaluation predictions, using only warm scores for adjustment.
    if eval_preds is not None:
        eval_keys = meta['eval_keys']
        if __xfunc_domain_adjust:
            for i in range(len(eval_keys)):
                pred = {target: eval_preds[target][i] for target in TARGETS}
                adjusted, _ = __xfunc_domain_adjust(pred, mse)
                for target, value in adjusted.items():
                    eval_preds[target][i] = value
        csv_file = os.path.join(model_dir, f'{symbol}_d{step}_eval_{__mode}.csv')
        save_predictions_to_csv(eval_actls, eval_preds, csv_file, TARGETS, key='Day', keys=eval_keys)
        eval_tmae = {target: tmae(eval_actls[target], eval_preds[target]) for target in TARGETS}
        save_errors_to_csv(eval_tmae, os.path.join(model_dir, f'{symbol}_d{step}_eval_error_{__mode}.csv'), TARGETS)

    # Print the best prediction and save to CSV
    pred_final = {target: global_best_final_preds[target][0] for target in TARGETS}
    adjusted_final, adjusted_tags = {}, ''
    if __xfunc_domain_adjust:
        adjusted_final, adjusted_tags = __xfunc_domain_adjust(pred_final.copy(), mse)
    else:
        adjusted_final = pred_final.copy()
    for target in adjusted_final.keys():
        global_best_final_preds[target][0] = adjusted_final[target]
    print(f'{symbol}:+{step}', end='')
    for target in TARGETS:
        if '_-' in target:
            print(f' {float(global_best_final_preds[target][0]) * 100:.2f}', end='')
            print(f'~{float(target_tmae[target]) * 100:.2f}', end='')
        else:
            print(f' {float(global_best_final_preds[target][0]):.2f}', end='')
            print(f'~{float(target_tmae[target]):.2f}', end='')
    print()
    save_errors_to_csv(target_tmae, os.path.join(model_dir, f'{symbol}_d{step}_error_{__mode}.csv'), TARGETS)
    result_dir = get_result_dir(symbol)
    result_file = os.path.join(result_dir, f'{symbol}_d{step}_p_{__mode}.csv')
    file_exists = os.path.exists(result_file)
    row = {'Date': end, 'Adjusted': adjusted_tags}
    row.update({k: float(v[0]) for k, v in global_best_final_preds.items()})
    pd.DataFrame([row]).to_csv(result_file, mode='a', index=False, header=not file_exists)
