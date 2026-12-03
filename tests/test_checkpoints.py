"""The release weight format: every released checkpoint re-encodes to identical metadata and arrays."""
import json
from pathlib import Path

import numpy as np
import pytest

from recursive_reasoning.checkpoints import load_weights, save_weights

ROOT = Path(__file__).resolve().parents[1]
RELEASED = sorted(p.stem for p in (ROOT / 'checkpoints').glob('*.npz'))


@pytest.mark.parametrize('name', RELEASED)
def test_released_weights_reencode_identically(name, tmp_path):
    src = ROOT / 'checkpoints' / f'{name}.npz'
    w = load_weights(src)
    with np.load(src, allow_pickle=False) as z:
        meta = json.loads(str(z['metadata']))
    out = tmp_path / 'weights.npz'
    save_weights(out, w['state_ema'], w['config'], w['step'], weights=meta['weights'], source_sha256=meta['source_sha256'])
    with np.load(src, allow_pickle=False) as a, np.load(out, allow_pickle=False) as b:
        assert a.files == b.files
        assert str(a['metadata']) == str(b['metadata'])
        for k in a.files:
            if k != 'metadata':
                assert a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k])


def test_six_released_checkpoints():
    assert RELEASED == ['attention_128', 'attention_192', 'attention_256', 'mlp_192_seed0', 'mlp_192_seed1', 'mlp_192_seed2']
