#!/usr/bin/env python3

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from spt._index import parse_index


def main():
    if len(sys.argv) not in (3, 4):
        print('Usage: python spt-train.py TASK [INDEX] SYMBOL')
        print()
        sys.exit(1)

    os.environ['SPT_TASK'] = sys.argv[1]
    if len(sys.argv) == 4:
        try:
            os.environ['SPT_DATE'] = str(parse_index(sys.argv[2]))
        except ValueError as e:
            sys.exit(str(e))
    else:
        os.environ.pop('SPT_DATE', None)
        from spt.task.cfg import __protocol
        if __protocol != 'static':
            sys.exit('Temporal learning requires TASK INDEX SYMBOL')
    symbol = sys.argv[-1]

    from spt.task.path import run_path
    with run_path(symbol):
        __run(symbol)


def __run(symbol):
    from itertools import chain

    from spt.__spt__.regression._parallel import candidate_pool
    from spt.dataset import dataset_create, dataset_splits
    from spt.task.path import basepath, fold_path
    from spt.regression import info, regress
    print()
    print(f'======================== {symbol} ========================')
    info(symbol)
    print(f'------------------------ {symbol} ------------------------')
    folds = iter(dataset_splits(symbol))
    first = next(folds)
    second = next(folds, None)
    multiple = second is not None
    rows = []
    with candidate_pool() as pool:
        for fold in chain([first], [] if second is None else [second], folds):
            with fold_path(fold[2], multiple):
                dataset_create(symbol, fold)
                rows.extend(regress(symbol, pool))
    if multiple:
        with open(os.path.join(basepath(symbol), 'summary.csv'), 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print(f'------------------------' + '-' * (len(symbol) + 2) + '------------------------')
    print()


if __name__ == '__main__':
    main()
