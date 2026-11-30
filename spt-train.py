#!/usr/bin/env python3

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from spt._index import parse_index


def main():
    if len(sys.argv) != 4:
        print('Usage: python spt-train.py TASK INDEX SYMBOL')
        print()
        sys.exit(1)

    os.environ['SPT_TASK'] = sys.argv[1]
    try:
        index = parse_index(sys.argv[2])
    except ValueError as e:
        print(str(e))
        sys.exit(1)
    os.environ['SPT_DATE'] = str(index)
    symbol = sys.argv[3]

    from spt.dataset import dataset_create
    from spt.regression import info, regress
    print()
    print(f'======================== {symbol} ========================')
    info(symbol)
    print(f'------------------------ {symbol} ------------------------')
    dataset_create(symbol)
    regress(symbol)
    print(f'------------------------' + '-' * (len(symbol) + 2) + '------------------------')
    print()


if __name__ == '__main__':
    main()
