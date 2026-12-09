import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spt.task import xfunc
from spt.__spt__.train.io import save_model_checkpoint, save_predictions_to_csv, save_errors_to_csv
from spt.task.cfg import __mode
from spt.task.path import (
    get_model_dir,
    get_result_dir,
)
from spt.task.train import TARGETS
from spt.task.train import (
    __xtrain_epochs_cold,
    __xtrain_epochs_warm,
    __xtrain_learning_rate,
)


def __report_error(actuals, predictions, percent=False):
    actuals = np.asarray(actuals, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    errors = np.abs(actuals - predictions)
    if percent:
        errors = np.abs((actuals - predictions) / (np.abs(actuals) + 1e-9))
    k = int(len(errors) * 0.05)
    if k:
        errors = np.sort(errors)[k:-k]
    return float(np.mean(errors) * (100 if percent else 1))


def __plot_ohlc_comparison(keys, actuals, predictions, title, path, *, color='red'):
    up, down = {'red': ('#c93640', '#168052'), 'green': ('#168052', '#c93640')}[color]
    columns = ('Open', 'High', 'Low', 'Close')
    actual = np.column_stack([actuals[col] for col in columns])
    predicted = np.column_stack([predictions[col] for col in columns])
    valid = np.isfinite(actual).all(axis=1) & np.isfinite(predicted).all(axis=1)
    days = pd.to_datetime([str(key).replace('-', '') for key in keys], format='%Y%m%d')[valid]
    x = np.arange(len(days))

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, sharey=True, layout='constrained')
    try:
        fig.suptitle(title)
        for ax, label, values in zip(axes, ('Actual', 'Predicted'), (actual, predicted)):
            opening, high, low, close = values[valid].T
            colors = np.where(close > opening, up, np.where(close < opening, down, '#626970'))
            ax.vlines(x, low, high, colors=colors, linewidth=1)
            ax.bar(x, np.abs(close - opening), bottom=np.minimum(opening, close), width=0.6,
                   color=colors, zorder=2)
            flat = close == opening
            ax.hlines(close[flat], x[flat] - 0.3, x[flat] + 0.3, colors=colors[flat], linewidth=1.5)
            ax.set_title(label, loc='left')
            ax.set_ylabel('Price')
            ax.grid(axis='y', alpha=0.2)
            ax.set_axisbelow(True)
        if len(days):
            ticks = np.linspace(0, len(days) - 1, min(7, len(days)), dtype=int)
            axes[-1].set_xticks(ticks, days[ticks].strftime('%Y-%m-%d'))
        axes[-1].set_xlabel('Date')
        fig.savefig(path, dpi=180)
    finally:
        plt.close(fig)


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
        *, color='red',
) -> None:
    if color not in ('red', 'green'):
        raise ValueError(f'Unknown OHLC color scheme {color!r}; expected red or green')
    has_ohlc = {'Open', 'High', 'Low', 'Close'}.issubset(TARGETS)
    __xfunc_domain_adjust = None if not xfunc.__xfunc_domain_adjust \
        else xfunc.get_domain_xfunc(xfunc.__xfunc_domain_adjust)
    __xfunc_domain_plot = xfunc.get_domain_xfunc(xfunc.__xfunc_domain_plot)
    plot_name, _ = xfunc.parse_xfunc(xfunc.__xfunc_domain_plot)
    __xfunc_domain_plot_recovery = xfunc.get_domain_xfunc(f'{plot_name}_recovery')

    end = meta['end']
    selection_keys = meta['selection_keys']
    max_values = meta['max_values']
    min_values = meta['min_values']

    model_dir = get_model_dir(symbol)

    adjusted_records = []
    mse = {target: global_best_models[target]['mse'] for target in TARGETS}
    for i in range(len(selection_keys)):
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
                'Key': selection_keys[i],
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

    target_tmae = {}
    for target in TARGETS:
        cluster = global_best_models[target]['cluster']
        pred_tmae = __report_error(global_actls[target], global_best_preds[target])
        target_tmae[target] = pred_tmae
        tag = global_best_models[target]['tag']
        window = global_best_models[target]['window']
        if '_-' not in target:
            pred_tmae_pct = __report_error(global_actls[target], global_best_preds[target], percent=True)
            plot_file = os.path.join(
                model_dir, f'_{target}_d{step}_{tag.lower()}_w{window}_{cluster}_{__mode}.png'
            )
            __xfunc_domain_plot(
                selection_keys,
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
                selection_keys,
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
                selection_keys,
                [x * 100 for x in global_actls[target]],
                [x * 100 for x in global_best_preds[target]],
                title=f'{left} -> {right} Change (Mean Error: {pred_tmae * 100:.2f}%)',
                ylabel='Change (%)',
                path=plot_file
            )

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
            pseudo_label=best.get('pseudo_label'),
            normalizer=meta['normalizer'], experiment=best['experiment']
        )

    if global_best_preds:
        csv_file = os.path.join(model_dir, f'{symbol}_d{step}_m_{__mode}.csv')
        save_predictions_to_csv(global_actls, global_best_preds, csv_file, TARGETS, key='Day', keys=selection_keys)
        if has_ohlc:
            path = os.path.join(model_dir, f'{symbol}_d{step}_ohlc_selection_{__mode}.png')
            __plot_ohlc_comparison(selection_keys, global_actls, global_best_preds, f'{symbol} · Selection', path, color=color)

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
        if has_ohlc:
            path = os.path.join(model_dir, f'{symbol}_d{step}_ohlc_validation_{__mode}.png')
            __plot_ohlc_comparison(eval_keys, eval_actls, eval_preds, f'{symbol} · Validation', path, color=color)
        eval_tmae = {target: __report_error(eval_actls[target], eval_preds[target]) for target in TARGETS}
        save_errors_to_csv(eval_tmae, os.path.join(model_dir, f'{symbol}_d{step}_eval_error_{__mode}.csv'), TARGETS)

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
