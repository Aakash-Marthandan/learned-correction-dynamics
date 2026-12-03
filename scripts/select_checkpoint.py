"""Rank saved checkpoints by the specified validation metrics.

For the paper's benchmark solvers, use the three options shown below.
Without them the script uses its historical depth-64 ranking rule.

    python scripts/select_checkpoint.py RUN_DIR --key val_t16_ema --second-key val_t16 --tie earliest
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path

def _opt(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default

def main():
    d = Path(sys.argv[1])
    key = _opt('--key', 'val_t64')
    key2 = _opt('--second-key', None)
    key3 = _opt('--third-key', None)
    plateau = _opt('--plateau-pp', None)
    tie = _opt('--tie', 'later')
    row = _opt('--row', 'monitor')
    assert row in ('monitor', 'val'), row
    assert tie in ('later', 'earliest'), tie
    banked = {int(re.search('ckpt_(\\d+)\\.pkl$', p.name).group(1)) for p in d.glob('ckpt_[0-9]*.pkl')}
    rows = []
    for l in (d / 'metrics.jsonl').read_text().splitlines():
        try:
            r = json.loads(l)
        except Exception:
            continue
        if row in r:
            m = dict(r[row])
            if row == 'val' and 'val_total' in m:
                m['val_frac'] = float(m['val_exact']) / max(int(m['val_total']), 1)
            if key in m:
                v2 = float(m[key2]) if key2 and key2 in m else 0.0
                v3 = float(m[key3]) if key3 and key3 in m else 0.0
                rows.append((int(m['step']), float(m[key]), v2, v3))
    cand = [(v, v2, v3, s) for s, v, v2, v3 in rows if s in banked]
    if not cand:
        print('NONE', file=sys.stderr)
        sys.exit(1)
    sgn = -1 if tie == 'earliest' else 1
    v, v2, v3, s = max(cand, key=lambda x: (x[0], x[1], x[2], sgn * x[3]))
    line = f'{s:06d} {v:.4f} {s}'
    if plateau is not None:
        vmax = max((c[0] for c in cand))
        line += f' {max((c[3] for c in cand if c[0] >= vmax - float(plateau)))}'
    print(line)
if __name__ == '__main__':
    main()
