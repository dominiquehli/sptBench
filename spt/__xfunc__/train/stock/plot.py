import matplotlib.dates as dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.dates import AutoDateLocator, DateFormatter
from matplotlib.ticker import MultipleLocator, FuncFormatter, MaxNLocator


def __parse_keys(keys):
    return pd.to_datetime([str(key).replace('-', '') for key in keys], format='%Y%m%d')


def plot_day_predictions(
        keys,
        actuals,
        predictions,
        title: str,
        ylabel: str,
        path: str,
        percent: bool = False
) -> None:
    df = pd.DataFrame({'actuals': actuals, 'predictions': predictions}, index=__parse_keys(keys))
    x_indices = np.arange(len(df))

    plt.figure(figsize=(6, 4))

    plt.plot(x_indices, df['actuals'], label='Actual Price', color='tab:blue', marker='o', markersize=2, linewidth=0.5)
    plt.scatter(x_indices, df['predictions'], label='Prediction', color='tab:orange', marker='o', s=9)

    for x, a, p in zip(x_indices, df['actuals'], df['predictions']):
        if pd.notna(a) and pd.notna(p):
            plt.plot([x, x], [a, p], color='brown', linewidth=1)

    plt.title(title)
    plt.ylabel(ylabel)

    y_min = min(df['actuals'].min(), df['predictions'].min())
    y_min = y_min * 0.5 if y_min > 0 else y_min * 1.5
    if y_min == 0:
        y_min = -min(df['actuals'].max(), df['predictions'].max()) * 0.2

    y_max = max(df['actuals'].max(), df['predictions'].max())
    y_max = y_max * 1.5 if y_max > 0 else y_max * 0.5
    if y_max == 0:
        y_max = -max(df['actuals'].min(), df['predictions'].min()) * 0.2

    plt.ylim(y_min, y_max)
    plt.legend(loc='lower right')
    plt.grid(True, linestyle='--', alpha=0.5)

    ax = plt.gca()

    for i in range(1, len(df)):
        delta_days = (df.index[i] - df.index[i - 1]).days
        if delta_days > 1:
            ax.axvspan(i - 0.6, i - 0.4, color='gray', alpha=0.15)
            if delta_days >= 5:
                ax.text(i - 0.5, ax.get_ylim()[1], f'{delta_days}',
                        ha='center', va='bottom', fontsize=8, color='gray')

    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))

    def format_date(x, pos):
        idx = int(x)
        if 0 <= idx < len(df):
            return df.index[idx].strftime('%Y-%m-%d')
        return ''

    ax.xaxis.set_major_formatter(FuncFormatter(format_date))
    plt.xticks(rotation=30, ha='right')

    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def plot_day_predictions_recovery(
        keys,
        actuals: np.ndarray,
        predictions: np.ndarray,
        title: str,
        ylabel: str,
        path: str
) -> None:
    keys = __parse_keys(keys)
    df = pd.DataFrame({'actuals': actuals, 'predictions': predictions}, index=keys)

    diffs = 100 * (df['predictions'] - df['actuals']) / df['actuals'].replace(0, np.nan)
    x_indices = np.arange(len(df))

    plt.figure(figsize=(6, 4))

    plt.plot(x_indices, diffs, marker='o', color='orange', label='Error', markersize=2, linewidth=0.5)
    plt.axhline(0, color='black', linewidth=0.3, linestyle='-')

    start_date_str = pd.Timestamp(df.index[0]).strftime('%Y-%m-%d')
    plt.axvline(x=0, color='red', linestyle='--', label=f'{start_date_str}', linewidth=1)

    plt.title(title)
    plt.ylabel(ylabel)
    plt.ylim(-17, 17)
    plt.grid(True, linestyle='--', alpha=0.5)

    ax = plt.gca()

    for i in range(1, len(df)):
        delta_days = (df.index[i] - df.index[i - 1]).days
        if delta_days > 1:
            ax.axvspan(i - 0.6, i - 0.4, color='gray', alpha=0.15)
            if delta_days >= 5:
                ax.text(i - 0.5, ax.get_ylim()[1], f'{delta_days}',
                        ha='center', va='bottom', fontsize=8, color='gray')

    def even_percent_formatter(x, pos):
        return f'{int(x)}%' if x % 2 == 0 else ''

    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))

    def format_date(x, pos):
        idx = int(x)
        if 0 <= idx < len(df):
            return df.index[idx].strftime('%Y-%m-%d')
        return ''

    ax.xaxis.set_major_formatter(FuncFormatter(format_date))
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_formatter(FuncFormatter(even_percent_formatter))
    ax.yaxis.grid(True, which='major', linestyle=':', linewidth=0.3, alpha=0.8)

    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.legend(loc='best')
    plt.savefig(path, dpi=300)
    plt.close()


def plot_day_predictions_segmented(
        keys,
        actuals,
        predictions,
        adjusted_dates,
        title: str,
        ylabel: str,
        path: str,
        percent: bool = False
) -> None:
    df = pd.DataFrame({'actuals': actuals, 'predictions': predictions}, index=__parse_keys(keys))
    full_dates = pd.date_range(df.index.min(), df.index.max())
    df = df.reindex(full_dates)

    plt.figure(figsize=(6, 4))

    plt.plot(df.index, df['actuals'], label='Actual Price', color='tab:blue', marker='o', markersize=2, linewidth=0.5)
    plt.scatter(df.index, df['predictions'], label='Predicted Price', color='tab:orange', marker='o', s=9)

    for x, a, p in zip(df.index, df['actuals'], df['predictions']):
        if pd.notna(a) and pd.notna(p):
            plt.plot([x, x], [a, p], color='brown', linewidth=1)

    if adjusted_dates:
        for key, date_list in adjusted_dates.items():
            color = {
                'hho': 'red',
                'hoh': 'red',
                'hhc': 'red',
                'hch': 'red',
                'hoch': 'purple',
                'llo': 'green',
                'lol': 'green',
                'llc': 'green',
                'lcl': 'green',
                'locl': 'navy',
            }.get(key, 'gray')
            for x in __parse_keys(date_list):
                if x in df.index:
                    plt.axvline(
                        x=dates.date2num(x.to_pydatetime()),
                        color=color,
                        linewidth=0.5,
                        linestyle='--',
                        alpha=0.7
                    )

    plt.title(title)
    plt.ylabel(ylabel)
    y_min = min(df['actuals'].min(), df['predictions'].min())
    y_min = y_min * 0.5 if y_min > 0 else y_min * 1.5
    if y_min == 0:
        y_min = -min(df['actuals'].max(), df['predictions'].max()) * 0.2
    y_max = max(df['actuals'].max(), df['predictions'].max())
    y_max = y_max * 1.5 if y_max > 0 else y_max * 0.5
    if y_max == 0:
        y_max = -max(df['actuals'].min(), df['predictions'].min()) * 0.2
    plt.ylim(y_min, y_max)
    plt.legend(loc='lower right')
    plt.grid(True, linestyle='--', alpha=0.5)

    from matplotlib.dates import AutoDateLocator, DateFormatter
    ax = plt.gca()
    locator = AutoDateLocator(minticks=4, maxticks=10)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(DateFormatter('%Y-%m-%d'))
    plt.xticks(rotation=30, ha='right')

    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def plot_day_predictions_recovery_segmented(
        keys,
        actuals: np.ndarray,
        predictions: np.ndarray,
        title: str,
        ylabel: str,
        path: str
) -> None:
    keys = __parse_keys(keys)
    df = pd.DataFrame({'actuals': actuals, 'predictions': predictions}, index=keys)
    full_dates = pd.date_range(df.index.min(), df.index.max())
    df = df.reindex(full_dates)

    diffs = 100 * (df['predictions'] - df['actuals']) / df['actuals'].replace(0, np.nan)

    plt.figure(figsize=(6, 4))
    plt.plot(df.index, diffs, marker='o', color='orange', label='Error', markersize=2, linewidth=0.5)

    plt.axhline(0, color='black', linewidth=0.3, linestyle='-')

    start_date_str = pd.Timestamp(df.index[0]).strftime('%Y-%m-%d')
    plt.axvline(df.index[0], color='red', linestyle='--', label=f'{start_date_str}', linewidth=1)

    plt.title(title)
    plt.ylabel(ylabel)
    plt.ylim(-17, 17)
    plt.grid(True, linestyle='--', alpha=0.5)

    def even_percent_formatter(x, pos):
        return f'{int(x)}%' if x % 2 == 0 else ''

    ax = plt.gca()
    locator = AutoDateLocator(minticks=4, maxticks=10)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(DateFormatter('%Y-%m-%d'))
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_formatter(FuncFormatter(even_percent_formatter))
    ax.yaxis.grid(True, which='major', linestyle=':', linewidth=0.3, alpha=0.8)
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.legend(loc='best')
    plt.savefig(path, dpi=300)
    plt.close()
