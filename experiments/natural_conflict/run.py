#!/usr/bin/env python3
"""Fresh CPU inference for the natural-conflict experiment (Section 4.2, Appendix A.7.1).

Runs the released Attention 192 seed-1 weights on the 64 pilot and 512 confirmation puzzles,
checks every untreated display against evidence/natural_conflict/, rebuilds the full and
matched-random transplants for the 37 selected puzzles, checks all 888 intervened endpoint
digits, compares the empty-mask forward pass with the native update on every edited input,
and then runs the saved-observation recount (python reproduce/natural_conflict.py --check).

    python scripts/download_artifacts.py weights    # once: fetches the additional weights
    python experiments/natural_conflict/run.py      # about 576 puzzles x 2 updates on CPU
    python experiments/natural_conflict/run.py --quick   # pilot plus the first 64 confirmation puzzles

The original experiment ran on CPU with JAX 0.10.2 and NumPy 2.5.1. Other backends or versions
can change marginal digit decisions; the runner stops at the first difference it finds.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from recursive_reasoning import dec_cell, model  # noqa: E402
from recursive_reasoning.checkpoints import load_weights  # noqa: E402
from recursive_reasoning.config import Config  # noqa: E402
from operations import masked_update, variants  # noqa: E402

EVIDENCE = ROOT / 'evidence/natural_conflict'
WEIGHTS = ROOT / 'checkpoints/seed_runs_and_factorial/attention_192_seed1.npz'
WEIGHTS_SHA256 = 'e7cdd035349128a39f2cb7947d1905dc241d93288decf54fb456919d3f112a5f'
SOURCE_CHECKPOINT_SHA256 = '45267905f1bd8ae246de403f3434c4408607a9fa09b4f03172a2e4cd8c63612f'  # S1@44000


class Solver:
    def __init__(self, weights_path):
        digest = hashlib.sha256(Path(weights_path).read_bytes()).hexdigest()
        if digest != WEIGHTS_SHA256:
            raise SystemExit(f'{weights_path} is not the released seed-1 file '
                             '(run python scripts/download_artifacts.py weights)')
        weights = load_weights(weights_path)
        self.jax, self.jnp, self.DC, self.M = jax, jnp, dec_cell, model
        self.cfg = Config(**weights['config'])
        self.params = jax.tree.map(jnp.asarray, weights['state']['model'])
        self.tv = jnp.asarray(weights['state']['table'][0])
        self.lm = np.asarray(self.params['dec']['lm_head'], np.float64)
        self.z0 = np.asarray(dec_cell.z0(self.cfg, 81))
        self._void1 = jax.nn.one_hot(jnp.full((9, 9), 10, jnp.int32), 11).transpose(2, 0, 1)
        self.eta, self.eta_z = model.eq_etas(self.params, self.cfg)
        assert float(self.eta_z) == 1.0 and jax.default_backend() == 'cpu'

        def native(params, puzzle, carry, is_first):
            fields = model.build_fields_soft(puzzle, self._void1)
            out = model.forward_fields(params, self.cfg, fields, t_norm=0., tau=1., rng=None,
                                       task_vec=self.tv, z_in=None if is_first else carry)
            return out.logits, out.z_fine
        self.first = jax.jit(jax.vmap(lambda p, x, z: native(p, x, z, True), in_axes=(None, 0, 0)))
        self.step = jax.jit(jax.vmap(lambda p, x, z: native(p, x, z, False), in_axes=(None, 0, 0)))
        self.masked = masked_update(self)

    def native_pair(self, puzzles, ids):
        """Fixed and Gaussian histories through two ordinary updates; displays after each."""
        x = jnp.asarray(puzzles.reshape(-1, 9, 9).astype(np.int32))
        fixed = np.broadcast_to(self.z0, (len(ids),) + self.z0.shape)
        gaussian = np.stack([np.random.default_rng([20261201, int(i), 1, 7]).standard_normal(self.z0.shape)
                             .astype(np.float32) for i in ids])
        initial_states, displays = [], []
        for start, step, fixed_start in ((fixed, self.first, True), (gaussian, self.step, False)):
            lg, z = step(self.params, x, jnp.asarray(start))
            if not fixed_start:
                start = jnp.asarray(start)
                z = start + self.eta_z * (z - start)
            initial_states.append(np.asarray(z))
            next_lg, _ = self.step(self.params, x, z)
            displays.append(np.stack([np.asarray(l).reshape(len(ids), 81, 11).argmax(-1)
                                      for l in (lg, next_lg)]))
        return np.stack(displays), initial_states


def native_screen(solver, data, is_pilot, limit=None):
    reference = data['displays' if is_pilot else 'predictions']
    ids, puzzles = data['ids'], data['puzzles']
    selected = set() if is_pilot else set(map(int, data['index']))
    kept = []
    for k in range(0, len(ids) if limit is None else limit, 64):
        displays, states = solver.native_pair(puzzles[k:k + 64], ids[k:k + 64])
        np.testing.assert_array_equal(displays, reference[:, :, k:k + 64],
                                      err_msg='Untreated displays differ from the saved experiment')
        for local in range(displays.shape[2]):
            if k + local in selected:
                kept.append(np.stack([z[local] for z in states]))
    return kept


def interventions(solver, screen, records, states):
    ix, edges, pid = screen['index'][:len(states)], screen['edge'], records['pid']
    expected = records['endpoint_digits'][:len(states)]
    actual = np.empty(expected.shape, dtype=np.int8)
    control = np.zeros((9, 81, 81), bool)
    gate = dict(current_flips=0, max_score_shift=0., relative_norm_or_displacement=0.)
    parity_grids = parity_points = 0
    parity_score_error = 0.
    for k in range(0, len(ix), 2):
        xs, carries, masks, jobs = [], [], [], []
        for p in range(k, min(k + 2, len(ix))):
            w, r, d = edges[p]
            cuts = [control.copy() for _ in range(3)]  # intact, conflict edges, matched other edges
            cuts[1][d - 1, [w, r], [r, w]] = True
            cuts[2][d - 1, [w, r], screen['alt'][p]] = True
            for di in (0, 1):
                for c, z in enumerate(variants(states[p], int(pid[p]), di, solver.lm, gate)):
                    for b, m in enumerate(cuts):
                        xs.append(screen['puzzles'][ix[p]])
                        carries.append(z)
                        masks.append(m)
                        jobs.append((p, di, c, b))
        valid = len(jobs)
        # Reproduce the registered 28-row intervention batch; padding has no cross-puzzle effect.
        while len(xs) < 28:
            xs.append(xs[0]); carries.append(carries[0]); masks.append(masks[0])
        xs = jnp.asarray(np.stack(xs).reshape(-1, 9, 9), dtype=jnp.int32)
        carries = np.stack(carries)
        logits = np.asarray(solver.masked(solver.params, xs, solver.tv, carries,
                                          np.stack(masks))).reshape(28, 81, 11)
        intact = np.array([i for i, row in enumerate(jobs) if row[3] == 0], int)
        pad = np.resize(intact, 28)
        native = np.asarray(solver.step(solver.params, xs[pad], carries[pad])[0]).reshape(28, 81, 11)
        np.testing.assert_array_equal(native[:len(intact)].argmax(-1), logits[intact].argmax(-1))
        delta = np.abs(native[:len(intact), :, 1:10] - logits[intact, :, 1:10])
        parity_score_error = max(parity_score_error, float(delta.max()))
        parity_grids += len(intact); parity_points += delta.size
        digits = logits[:valid].argmax(-1)
        for i, (p, di, c, b) in enumerate(jobs):
            actual[p, di, c, b] = digits[i, edges[p, :2]]
    np.testing.assert_array_equal(actual, expected, err_msg='Intervened endpoint digits differ from the saved experiment')
    assert gate['current_flips'] == 0 and gate['max_score_shift'] < 1e-4 and gate['relative_norm_or_displacement'] < 1e-9
    return dict(edited_native_grids_checked=parity_grids, edited_native_digit_scores_checked=parity_points,
                maximum_native_vs_empty_mask_score_difference=parity_score_error,
                endpoint_digits_checked=int(actual.size), current_score_audit=gate)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--weights', type=Path, default=WEIGHTS, help='the released seed-1 weights')
    ap.add_argument('--quick', action='store_true',
                    help='pilot plus the first 64 confirmation puzzles and their complete intervention pairs')
    args = ap.parse_args()
    for protocol in ('pilot', 'confirmation'):
        expected = (EVIDENCE / f'{protocol}_protocol.sha256').read_text().split()[0]
        assert hashlib.sha256((EVIDENCE / f'{protocol.upper()}_PROTOCOL.md').read_bytes()).hexdigest() == expected
    with (np.load(EVIDENCE / 'pilot_records.npz', allow_pickle=False) as pilot,
          np.load(EVIDENCE / 'screen.npz', allow_pickle=False) as screen,
          np.load(EVIDENCE / 'intervention_records.npz', allow_pickle=False) as rec):
        pilot, screen, rec = dict(pilot), dict(screen), dict(rec)
    solver = Solver(args.weights)
    native_screen(solver, pilot, True)
    print('Pilot: all 64 ordinary trajectories match.', flush=True)
    states = native_screen(solver, screen, False, limit=64 if args.quick else None)
    if args.quick:
        states = states[:len(states) - len(states) % 2]
    print(f'Confirmation: ordinary trajectories match; {len(states)} selected puzzles forked.', flush=True)
    audit = interventions(solver, screen, rec, states)
    audit.update(pilot_puzzles=len(pilot['ids']), confirmation_puzzles=64 if args.quick else len(screen['ids']),
                 selected_puzzles=len(states), source_checkpoint_sha256=SOURCE_CHECKPOINT_SHA256,
                 jax_version=jax.__version__, numpy_version=np.__version__, backend=jax.default_backend())
    print(json.dumps(audit, indent=2), flush=True)
    if not args.quick:
        subprocess.run([sys.executable, str(ROOT / 'reproduce/natural_conflict.py'), '--check'], check=True, cwd=ROOT)


if __name__ == '__main__':
    main()
