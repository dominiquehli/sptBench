from typing import Dict, Tuple


def __adjust_by_mse(pred: Dict[str, float], mse: Dict[str, float], targets: list) -> Tuple[Dict[str, float], str]:
    changed = ''
    adjusted = {}
    levels = {'Low': 0, 'Open': 1, 'Close': 1, 'High': 2}

    # Preserve the most reliable predictions first.
    # For equal MSEs, preserve Open, Close, Low and High in this order.
    for target in sorted(targets, key=lambda t: (mse[t], ['Open', 'Close', 'Low', 'High'].index(t))):
        value = pred[target]
        lower = [t for t in adjusted if levels[t] < levels[target]]
        upper = [t for t in adjusted if levels[t] > levels[target]]
        anchor = None
        if lower:
            key = max(lower, key=lambda t: adjusted[t])
            if value < adjusted[key]:
                value = adjusted[key]
                anchor = key
        if upper:
            key = min(upper, key=lambda t: adjusted[t])
            if value > adjusted[key]:
                value = adjusted[key]
                anchor = key
        adjusted[target] = value
        if anchor is not None:
            # Record the trigger, the adjusted target and its reference target.
            trigger = target if target in ['High', 'Low'] else anchor
            changed = f'{changed}{trigger[0].lower()}{target[0].lower()}{anchor[0].lower()}'

    return {target: adjusted[target] for target in targets}, changed


def adjust_chl_by_mse(pred: Dict[str, float], mse: Dict[str, float]) -> Tuple[Dict[str, float], str]:
    return __adjust_by_mse(pred, mse, ['Close', 'High', 'Low'])


def adjust_ochl_by_mse(pred: Dict[str, float], mse: Dict[str, float]) -> Tuple[Dict[str, float], str]:
    return __adjust_by_mse(pred, mse, ['Open', 'Close', 'High', 'Low'])
