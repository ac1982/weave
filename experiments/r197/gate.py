"""Validate labels, splits and pair structure before GPU work."""
import argparse
import json
import traceback
from . import common as c

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--tasks', type=int, nargs='+', default=range(1, 19))
    p.add_argument('--visual', action='store_true')
    p.add_argument('--full', action='store_true')
    a=p.parse_args()
    good=True
    for i in a.tasks:
        try:
            d, stats=c.make(i,a.visual,2026,tiny=not a.full)
            print(i, c.module(i,a.visual).INFO[i], {s: v['distinct'] for s,v in stats.items()},flush=True)
            del d
        except Exception:
            good=False
            traceback.print_exc()
    if not good:
        raise SystemExit(1)
