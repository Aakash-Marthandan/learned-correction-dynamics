"""Research implementation; see docs/PROVENANCE.md and third_party/NOTICE.md."""
import json
import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest
ROOT = Path(__file__).resolve().parents[1]
CKPT = ROOT / 'checkpoints' / 'attention_128.npz'
NPZ = ROOT / 'evidence' / 'smoke_inputs.npz'

@pytest.mark.skipif(not (CKPT.exists() and NPZ.exists()), reason='release checkpoint or smoke data absent')
def test_bank_resume_bit_identical(tmp_path):
    env = dict(os.environ, JAX_PLATFORMS='cpu')
    base = [sys.executable, str(ROOT / 'scripts' / 'evaluate.py'), '--ckpt', str(CKPT), '--npz', str(NPZ), '--split', 'test', '--subsample', '8', '--batch', '4', '--t-total', '8', '--k-init', '2']
    ref = tmp_path / 'ref'
    subprocess.run(base + ['--out', str(ref)], env=env, check=True, capture_output=True)
    res = tmp_path / 'res'
    p1 = subprocess.run(base + ['--out', str(res), '--bank-every', '0.0001'], env=dict(env, SX_TEST_ABORT_AFTER='4'), capture_output=True)
    assert p1.returncode == 3
    assert (res / 'partial_all.npz').exists()
    subprocess.run(base + ['--out', str(res), '--bank-every', '0.0001'], env=env, check=True, capture_output=True)
    assert not (res / 'partial_all.npz').exists()
    a = np.load(ref / 'records_all.npz')
    b = np.load(res / 'records_all.npz')
    assert sorted(a.files) == sorted(b.files)
    for k in a.files:
        assert np.array_equal(a[k], b[k]), f'records differ on {k}'
    sa = json.loads((ref / 'summary_all.json').read_text())
    sb = json.loads((res / 'summary_all.json').read_text())
    for k in set(sa) - {'wall_s'}:
        assert sa[k] == sb[k], f'summary differs on {k}'

def test_candidate_seeds_independent_of_batch_partition():
    # The RNG contract is invariant to batching. Floating-point model trajectories
    # are not: JAX may choose different matrix kernels for different batch shapes.
    from recursive_reasoning.evaluation import mi_z0, mi_z0_device
    ids = np.array([1, 3, 8, 17, 21, 30, 42, 91])
    for mode in ('gauss', 'trunc', 'perturb'):
        kwargs = dict(mi_seed=20260908, j=2, shape=(2, 3, 4), sigma=1.,
                      mode=mode, z_init=np.zeros((2, 3, 4)), eps=.5)
        full = np.asarray(mi_z0_device(ids=ids, **kwargs))
        split = np.concatenate([np.asarray(mi_z0_device(ids=g, **kwargs))
                                for g in np.split(ids, 4)])
        np.testing.assert_array_equal(full, split)
        host = np.stack([mi_z0(idx=i, **kwargs) for i in ids])
        host_split = np.concatenate([np.stack([mi_z0(idx=i, **kwargs) for i in g])
                                     for g in np.split(ids, 4)])
        np.testing.assert_array_equal(host, host_split)
