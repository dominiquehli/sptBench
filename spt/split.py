"""Generate record positions independently of datasets, models and preprocessing."""

from random import Random


def __count(value, name, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f'split_{name} must be an integer >= {minimum}')
    return value


def split_records(size, protocol, options, groups=None, history=0):
    """Yield disjoint train, selection and validation positions in the original record axis."""
    __count(size, 'record_count', 1)
    __count(history, 'history', 0)
    if history and protocol != 'temporal':
        raise ValueError('Only temporal records have preceding window history')
    kind = options.get('type', 'chronological')
    ordered = kind in ('chronological', 'rolling')
    grouped = kind in ('group', 'group_kfold')
    cross = kind in ('kfold', 'group_kfold')
    if not (ordered or grouped or cross or kind == 'random'):
        raise ValueError(f'Unsupported split type {kind!r}')
    if protocol not in ('static', 'temporal') or (protocol == 'temporal' and not ordered):
        raise ValueError(f'Incompatible protocol {protocol!r} and split {kind!r}')

    allowed = {'type', 'rounds', 'seed', 'train', 'selection', 'validation'}
    if grouped:
        allowed.add('selection_groups')
        if options.get('selection') is not None:
            raise ValueError(f'{kind} requires split_selection_groups instead of a record quota')
    if kind == 'group':
        allowed.update(('train_groups', 'validation_groups'))
        if any(options.get(key) is not None for key in ('train', 'validation')):
            raise ValueError('Group holdout requires group counts only')
    if cross:
        allowed.add('folds')
    if kind == 'rolling':
        allowed.update(('advance', 'expanding'))
    unexpected = options.keys() - allowed
    if unexpected:
        raise ValueError(f'Unsupported split options for {kind}: {sorted(unexpected)}')

    rounds = __count(options.get('rounds', 1), 'rounds', 1)
    seed = __count(options.get('seed', 24), 'seed', 0)
    if ordered and rounds != 1:
        raise ValueError('Ordered splits require a single round')
    positions = range(history, size)
    if grouped:
        if groups is None or len(groups) != size or any(g is None or g != g for g in groups):
            raise ValueError('Group splitting requires an identifier for every record')
        members = {}
        for pos, group in enumerate(groups):
            members.setdefault(group, []).append(pos)
        units = list(members)
    else:
        units = positions

    suffix = '_groups' if grouped else ''
    selection = __count(options.get('selection' + suffix), 'selection' + suffix, 1)
    if cross:
        folds = __count(options.get('folds', 5), 'folds', 2)
        if folds > len(units) or len(units) - (len(units) + folds - 1) // folds <= selection:
            raise ValueError('Insufficient records or groups for cross-validation and selection')
        for key in ('train', 'validation'):
            if options.get(key) is not None:
                __count(options[key], key, 1)
    else:
        train = __count(options.get('train' + suffix), 'train' + suffix, 1)
        validation = __count(options.get('validation' + suffix, 0), 'validation' + suffix, 0)
        length = train + selection + validation
        if length > len(units):
            raise ValueError(f'Split needs {length} eligible records or groups, found {len(units)}')

    def partition(train_units, selection_units, validation_units, round_idx, fold, unused=()):
        result = {'type': kind, 'protocol': protocol, 'round': round_idx, 'fold': fold,
                  'split_seed': seed + round_idx}
        for key, part in [('train', train_units), ('selection', selection_units),
                          ('validation', validation_units), ('unused', unused)]:
            if grouped:
                result[key] = [pos for group in part for pos in members[group]]
            else:
                result[key] = list(part)
            if cross and key in ('train', 'validation') and options.get(key) is not None:
                if options[key] != len(result[key]):
                    raise ValueError(f'split_{key} conflicts with fold {fold} count {len(result[key])}')
        return result

    if ordered:
        starts = [len(units) - length]
        expanding = False
        if kind == 'rolling':
            advance = __count(options.get('advance'), 'advance', 1)
            expanding = options.get('expanding', False)
            if type(expanding) is not bool:
                raise ValueError('split_expanding must be boolean')
            starts = range(0, len(units) - length + 1, advance)
        for fold, start in enumerate(starts):
            cut = start + train
            yield partition(units[0 if expanding else start:cut], units[cut:cut + selection],
                            units[cut + selection:start + length], 0, fold)
        return

    for round_idx in range(rounds):
        order = list(units)
        Random(seed + round_idx).shuffle(order)
        if not cross:
            cut = train + selection
            yield partition(order[:train], order[train:cut], order[cut:length],
                            round_idx, 0, order[length:])
            continue
        width, extra = divmod(len(order), folds)
        start = 0
        for fold in range(folds):
            end = start + width + int(fold < extra)
            dev = order[:start] + order[end:]
            yield partition(dev[selection:], dev[:selection], order[start:end], round_idx, fold)
            start = end
