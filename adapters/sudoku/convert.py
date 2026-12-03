#!/usr/bin/env python3
"""Convert the released Sudoku-Extreme models (TRM, CGAR, EqR) to this repository's evaluator and
check each conversion against the model's own PyTorch code.

The released weights map into our TRM cell (src/recursive_reasoning/trm_cell.py): token rows shift
by one (their PAD 0 becomes our VOID 10; their 1..10 our 0..9); the puzzle prefix is their single
512-vector on prefix row 0 (zeros elsewhere, as their padding); the heads are transposed; and their
H_init / L_init buffers are carried as parameters. EqR draws these buffers at random in its code
(it has no fixed start), so the conversion stores one truncated-normal draw (seed 20260907) as a
labelled start. TRM and CGAR use lambda = beta = 0. EqR uses lambda = 0.05 (its 0.95 mixing) and
beta = 0.01 (its training noise, applied at evaluation only with --seg-noise-beta), and is converted
from its EMA weights, the published headline. Paper: Section 2.1 and Appendix A.2.3.

    python adapters/sudoku/convert.py --data data/sudoku_extreme_seed0_mon512.npz

For each model this writes <out>/<tag>.npz in the release weight format (evaluate it with
scripts/evaluate.py) and <out>/<tag>_port_check.json: their PyTorch float32 code (no noise) against
our JAX float32 on the first --n of 256 rating-stratified test puzzles for --D outer iterations,
both from the fixed start. The check is compared with the one recorded for the paper
(evidence/port_checks/). Each source checkpoint must match its pinned SHA-256. Assets: README.md.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'src'))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update('jax_default_matmul_precision', 'highest')
from recursive_reasoning import sudoku_extreme as SX, trm_cell as TC  # noqa: E402
from recursive_reasoning.checkpoints import save_weights  # noqa: E402
from recursive_reasoning.config import Config  # noqa: E402
import field_models as FM  # noqa: E402

MODELS = {
    'trmpub': dict(fm='trm', kw={}, lam=0.0, beta=0.0, weights='released',
                   source='trm_alphaxiv/step_32550_sudoku_epoch50k',
                   sha256='5a5e37d7b1a8d16a9c9f24961ac7cfd83c7c58ecd62fdfbacf968f71ea91ea4e',
                   note='alphaXiv/trm-model-sudoku step_32550_sudoku_epoch50k (TRM-MLP)'),
    'cgar': dict(fm='trmc', kw={}, lam=0.0, beta=0.0, weights='released',
                 source='trm_cgar/pytorch_model.bin',
                 sha256='25abca254c6df007878162cb11fd064db344f51e2889d32deef2f0859c6265e0',
                 note='Kaleemullah/trm-cgar-sudoku pytorch_model.bin (curriculum-trained TRM-MLP)'),
    'eqr': dict(fm='eqr', kw={'use_ema': True, 'noise_scale': 0.0}, lam=0.05, beta=0.01, weights='ema',
                source='eqr/sudoku-extreme/eqr.pth',
                sha256='258b1f0a90003a2db0de0c8df7831683ffce00de295ed4bba15dc8e599920d26',
                note='locuslab/EqR-model sudoku-extreme (EMA weights, the published headline)'),
}
EQR_BUF_SEED = 20260907
TEMPLATE = json.loads((HERE / 'conversion_template.json').read_text())


def torch_sd(m):
    return {k: v.detach().float().cpu().numpy() for k, v in m.inner.state_dict().items()}


def conv(W, H0, L0):
    tok = np.zeros((11, 512), np.float32)
    tok[:10] = W['embed_tokens.embedding_weight'][1:11]
    tok[10] = W['embed_tokens.embedding_weight'][0]
    lm = np.zeros((512, 11), np.float32)
    lm[:, :10] = W['lm_head.weight'][1:11].T
    lm[:, 10] = W['lm_head.weight'][0]
    pe = np.zeros((16, 512), np.float32)
    pe[0] = W['puzzle_emb.weights'][0]
    q = {'w': np.ascontiguousarray(W['q_head.weight'].T), 'b': np.ascontiguousarray(W['q_head.bias'])}
    blocks = [{'mlp_t': {'gate_up': np.ascontiguousarray(W[f'L_level.layers.{i}.mlp_t.gate_up_proj.weight'].T),
                         'down': np.ascontiguousarray(W[f'L_level.layers.{i}.mlp_t.down_proj.weight'].T)},
               'mlp': {'gate_up': np.ascontiguousarray(W[f'L_level.layers.{i}.mlp.gate_up_proj.weight'].T),
                       'down': np.ascontiguousarray(W[f'L_level.layers.{i}.mlp.down_proj.weight'].T)}}
              for i in range(2)]
    return {'tok_emb': tok, 'puzzle_emb': pe, 'lm_head': lm, 'q_head': q, 'blocks': blocks,
            'H_init': np.asarray(H0, np.float32), 'L_init': np.asarray(L0, np.float32)}


def trunc_normal_np(rng, shape, std=1.0):
    """HRM/EqR trunc_normal_init_(std): normal truncated at +-2, rescaled so the truncated std is `std`."""
    from scipy.special import erfinv
    a_, b_ = math.erf(-2 / math.sqrt(2)), math.erf(2 / math.sqrt(2))
    z_ = (b_ - a_) / 2
    c_ = (2 * math.pi) ** -0.5
    pdf = c_ * math.exp(-2.0)
    comp = std / math.sqrt(1 - (2 * pdf + 2 * pdf) / z_)
    u = rng.uniform(a_, b_, size=shape)
    return np.clip(erfinv(u) * math.sqrt(2) * comp, -2 * comp, 2 * comp).astype(np.float32)


def build(spec):
    m = FM.load(spec['fm'], 'cpu', torch.float32, **spec['kw'])
    W = torch_sd(m)
    if spec['fm'] == 'eqr':
        rng = np.random.default_rng(EQR_BUF_SEED)
        H0, L0 = trunc_normal_np(rng, (512,)), trunc_normal_np(rng, (512,))
        m.H_init, m.L_init = torch.from_numpy(H0), torch.from_numpy(L0)  # the check uses the same labelled start
    else:
        H0, L0 = W['H_init'], W['L_init']
    params = conv(W, H0, L0)
    cfg_d = dict(TEMPLATE['config'])
    cfg_d.update(cell_kind='trm', trm_hidden=512, trm_layers=2, trm_h_cycles=3, trm_l_cycles=6, trm_puzzle_emb_len=16,
                 trm_expansion=4.0, trm_lambda=float(spec['lam']), trm_beta=float(spec['beta']), trm_ri_sigma=0.0, T=16)
    defaults = Config()
    cfg = Config(**{k: type(getattr(defaults, k))(v) for k, v in cfg_d.items()})
    eq = {k: np.asarray(v, np.float32) for k, v in TEMPLATE['eq'].items()}
    table = np.asarray(TEMPLATE['table'], np.float32)
    state = {'model': {'eq': eq, 'trm': params}, 'table': table}
    return state, cfg_d, cfg, m, params


def check(tag, cfg, m, params, data, n, D):
    d = SX.load_prepared(data)
    ids = SX.stratified_subsample(d['test_rating'], 256, 20260821)[:n]
    puz = d['test_q'][ids].astype(np.int32)
    sol = d['test_a'][ids].reshape(n, 81).astype(np.int64)
    pjx = jax.tree.map(jnp.asarray, params)
    batch = m.tokens(puz.astype(np.int64))
    st = m.init_state(n, 'fixed')
    seg = jax.jit(lambda p_, emb, zH, zL: TC.segment(p_, cfg, emb, zH, zL))
    emb = jax.vmap(lambda x: TC.embed(pjx, cfg, x))(jnp.asarray(puz))
    z = jnp.broadcast_to(TC.z0(cfg, 81, p=pjx), (n,) + tuple(TC.carry_shape(cfg, 81)))
    zH, zL = z[:, 0], z[:, 1]
    rows, exact_jax = [], []
    for t in range(D):
        zH, zL = jax.vmap(lambda e, h, l: seg(pjx, e, h, l))(emb, zH, zL)
        lg_j, q_j = jax.vmap(lambda h: TC.readout(pjx, cfg, h, (9, 9)))(zH)
        st, lg_t, q_t = m.step(st, batch)
        a9 = np.asarray(lg_j)[..., 1:10].reshape(n, 81, 9)
        b9 = m.logits9(lg_t).numpy()
        ex_j = (a9.argmax(-1) + 1 == sol).all(1)
        ex_t = (b9.argmax(-1) + 1 == sol).all(1)
        exact_jax.append(ex_j)
        rows.append(dict(t=t + 1, max_abs=float(np.abs(a9 - b9).max()), mean_abs=float(np.abs(a9 - b9).mean()),
                         scale=float(np.abs(b9).mean()), argmax_agree=float((a9.argmax(-1) == b9.argmax(-1)).mean()),
                         exact_jax=float(ex_j.mean()), exact_torch=float(ex_t.mean()),
                         exact_agree=float((ex_j == ex_t).mean()),
                         q_max_abs=float(np.abs(np.asarray(q_j)[:, 0] - q_t.numpy()).max())))
    return dict(tag=tag, n=n, D=D, idx=ids.tolist(), rows=rows, step1_max_abs=rows[0]['max_abs'],
                step1_scale=rows[0]['scale'], exact_agree_D=rows[-1]['exact_agree'], exact_jax_D=rows[-1]['exact_jax'],
                exact_torch_D=rows[-1]['exact_torch'], exact_jax_by_step=np.stack(exact_jax).astype(np.uint8).T.tolist())


def compare_recorded(tag, chk):
    path = ROOT / 'evidence/port_checks' / f'{tag}.json'
    if not path.exists():
        return 'no recorded check'
    rec = json.loads(path.read_text())
    same_ids = [int(i) for i in rec['idx']] == chk['idx'] if 'idx' in rec else None
    same_flags = rec.get('exact_jax_by_step') == chk['exact_jax_by_step'] if 'exact_jax_by_step' in rec else None
    keys = [k for k in ('step1_max_abs', 'exact_agree_D', 'exact_jax_D', 'exact_torch_D') if k in rec]
    diffs = {k: abs(float(rec[k]) - float(chk[k])) for k in keys}
    return dict(same_puzzles=same_ids, same_exact_flags=same_flags, max_metric_difference=max(diffs.values()) if diffs else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', default='trmpub,cgar,eqr')
    ap.add_argument('--data', required=True, help='a prepared Sudoku-Extreme split (scripts/prepare_data.py)')
    ap.add_argument('--n', type=int, default=64)
    ap.add_argument('--D', type=int, default=16)
    ap.add_argument('--out', type=Path, default=ROOT / 'external/sudoku/converted')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for tag in a.models.split(','):
        t0 = time.time()
        spec = MODELS[tag]
        src = FM.CK / spec['source']
        digest = hashlib.sha256(src.read_bytes()).hexdigest()
        if digest != spec['sha256']:
            raise SystemExit(f'{tag}: {src} does not match the pinned SHA-256 (see README.md)')
        state, cfg_d, cfg, m, params = build(spec)
        n_arrays = save_weights(a.out / f'{tag}.npz', state, cfg_d, step=0, weights=spec['weights'], source_sha256=digest)
        chk = check(tag, cfg, m, params, a.data, a.n, a.D)
        chk.update(note=spec['note'], source_sha256=digest, wall_s=round(time.time() - t0, 1),
                   recorded=compare_recorded(tag, chk))
        (a.out / f'{tag}_port_check.json').write_text(json.dumps(chk, indent=1) + '\n')
        print(f"{tag}: {n_arrays} arrays -> {a.out / (tag + '.npz')} | step-1 max|dlogit| {chk['step1_max_abs']:.2e} "
              f"(scale {chk['step1_scale']:.1f}) | D{a.D} exact jax {100 * chk['exact_jax_D']:.1f}% torch "
              f"{100 * chk['exact_torch_D']:.1f}% agree {100 * chk['exact_agree_D']:.1f}% | recorded check: {chk['recorded']}",
              flush=True)


if __name__ == '__main__':
    main()
