"""Verify prepared dataset arrays against the paper's split manifest."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('data',type=Path)
a=p.parse_args()
expected=json.loads((ROOT/'evidence/split_manifest.json').read_text())
with np.load(a.data,allow_pickle=False) as z:
    for k,h in expected['array_sha256'].items():
        actual=hashlib.sha256(np.ascontiguousarray(z[k]).tobytes()).hexdigest()
        if actual!=h:raise SystemExit(f'Dataset mismatch: {k}')
print('Training, validation and complete test arrays match the recorded split.')
