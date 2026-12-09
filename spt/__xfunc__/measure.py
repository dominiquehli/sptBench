import numpy as np


def __arrays(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return y_true.ravel(), y_pred.ravel()


def __trim_errors(errors, trim):
    if not 0 <= trim < 0.5:
        raise ValueError('trim must be in [0, 0.5)')
    k = int(len(errors) * trim)
    if not k:
        return errors
    errors_sorted = np.sort(errors)
    return errors_sorted[k:-k]


def __percent_errors(y_true, y_pred, eps):
    if not np.isfinite(eps) or eps <= 0:
        raise ValueError('eps must be finite and positive')
    return np.abs((y_true - y_pred) / (np.abs(y_true) + eps))


def __mse(y_true, y_pred) -> float:
    y_true, y_pred = __arrays(y_true, y_pred)
    return float(np.mean((y_true - y_pred) ** 2))


def __mse_robust(y_true, y_pred, k):
    y_true, y_pred = __arrays(y_true, y_pred)
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or k < 0:
        raise ValueError('k must be a non-negative integer')
    errors = np.abs(y_true - y_pred)
    k = min(k, len(errors) - 1)
    if k:
        errors = np.sort(errors)[:-k]
    return float(np.mean(errors ** 2))


def mse(y_true, y_pred) -> float:
    return __mse(y_true, y_pred)


def mse_robust(y_true, y_pred, k=1):
    return __mse_robust(y_true, y_pred, k)


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(__mse(y_true, y_pred)))


def rmse_robust(y_true, y_pred) -> float:
    return float(np.sqrt(__mse_robust(y_true, y_pred)))


def tae(y_true, y_pred, trim=0.05):
    y_true, y_pred = __arrays(y_true, y_pred)
    abs_err = np.abs(y_true - y_pred)
    return float(np.median(__trim_errors(abs_err, trim)))


def tae_percent(y_true, y_pred, trim=0.05, eps=1e-9) -> float:
    y_true, y_pred = __arrays(y_true, y_pred)
    abs_pct = __percent_errors(y_true, y_pred, eps)
    return float(np.median(__trim_errors(abs_pct, trim)) * 100)


def tmae(y_true, y_pred, trim=0.05):
    y_true, y_pred = __arrays(y_true, y_pred)
    abs_err = np.abs(y_true - y_pred)
    return float(np.mean(__trim_errors(abs_err, trim)))


def tmae_percent(y_true, y_pred, trim=0.05, eps=1e-9) -> float:
    y_true, y_pred = __arrays(y_true, y_pred)
    abs_pct = __percent_errors(y_true, y_pred, eps)
    return float(np.mean(__trim_errors(abs_pct, trim)) * 100)


def r2(y_true, y_pred) -> float:
    y_true, y_pred = __arrays(y_true, y_pred)
    if np.all(y_true == y_true[0]):
        return float('nan')
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot != 0 else float('nan')


def r2_loss(y_true, y_pred) -> float:
    y_true, y_pred = __arrays(y_true, y_pred)
    if np.all(y_true == y_true[0]):
        return float('nan')
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(ss_res / ss_tot) if ss_tot != 0 else float('nan')
