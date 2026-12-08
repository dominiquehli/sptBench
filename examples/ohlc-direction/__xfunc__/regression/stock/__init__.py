from spt.__xfunc__.regression.stock._data import get_trade_dates, read_data_day_csv
from spt.task.regression import SCHEMA_FEATURES


def load_direction(symbol, cluster):
    dates = get_trade_dates()
    data = {}
    for key in dict.fromkeys([symbol, *cluster]):
        frame = read_data_day_csv(key, dates[-1]).reindex(dates)
        values = frame[SCHEMA_FEATURES].copy()
        if key == symbol:
            close = frame['Close']
            previous = close.shift(1)
            values['Direction'] = close.gt(previous).astype('Int64').where(close.notna() & previous.notna())
        data[key] = values
    return data
