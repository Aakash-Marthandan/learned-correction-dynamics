"""Train a released Sudoku recipe; the segmented update is in src/recursive_reasoning/training.py."""
import argparse
import dataclasses
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import jax
import jax.numpy as jnp
import numpy as np
import optax
from recursive_reasoning import episodic as E, sudoku_extreme as SX, model as M
from recursive_reasoning.config import Config, config_record
from recursive_reasoning import training as engine


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recipe', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, help='Override total schedule budget')
    p.add_argument('--stop-after', type=int, help='Stop at this update without changing the schedule')
    p.add_argument('--single-device', action='store_true')
    p.add_argument('--smoke', action='store_true', help='Three tiny CPU-compatible updates; not a benchmark run')
    args = p.parse_args()
    recipe = json.loads(args.recipe.read_text())
    cfg = Config(**recipe['config'])
    if cfg.dec_dropout and not (0.0 < cfg.dec_dropout < 1.0 and cfg.cell_kind == 'dec'
                                and 'attn' in (cfg.dec_token_mixer, cfg.dec_coupling_kind)):
        raise ValueError('dec_dropout applies only to the attention mixers of the digit-field cell')
    settings = dict(recipe['training'])
    settings.setdefault('sudoku_orbit_online', False)
    settings.setdefault('monitor_chunk', 128)
    if args.steps is not None:
        settings['steps'] = args.steps
    if args.single_device:
        settings['dp'] = False
    if args.smoke:
        cfg = dataclasses.replace(cfg, dec_width=16, dec_attn_heads=2,
                                  dec_attn_dk=4, dec_tok_dk=8,
                                  trm_layers=1, trm_h_cycles=1, trm_l_cycles=1,
                                  T=2, remat=False)
        settings.update(steps=3, batch=4, warmup=1, sudoku_aug=0,
                        monitor_every=0, ckpt_every=3, grid_every=3,
                        log_every=1, dp=False)
    if cfg.cell_kind not in ('dec', 'trm') or cfg.canvas != 9:
        raise ValueError('This training entry point supports the Sudoku field and TRM cells')
    budget = settings['steps']
    if budget <= settings['warmup']:
        raise ValueError('Training budget must exceed warmup')
    if args.stop_after is not None:
        if not 0 < args.stop_after <= budget:
            raise ValueError('--stop-after must be within the schedule budget')
        settings['steps'] = args.stop_after
    a = SimpleNamespace(**settings)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    engine.MON_CHUNK = a.monitor_chunk
    corpus, val = SX.build_corpus_extreme(str(args.data), n_aug=a.sudoku_aug,
                                         seed=a.seed, digit_aug=a.sudoku_digit_aug,
                                         layout='native9')
    dev = E.corpus_to_device(corpus)
    n_tasks = len(corpus.task_ids)
    k_model, k_table, rng = jax.random.split(jax.random.PRNGKey(a.seed), 3)
    state = dict(model=M.init_params(k_model, cfg), table=E.init_table(k_table, n_tasks, cfg.d_task))
    sched = optax.warmup_cosine_decay_schedule(0.0, a.lr, a.warmup, budget, end_value=a.lr_end)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, b2=a.beta2, weight_decay=a.wd))
    opt_state = opt.init(state)
    ema = jax.tree.map(lambda x: x, state) if a.ema > 0 else None
    latest = out / 'ckpt_latest.pkl'
    start = 0
    if latest.exists():
        saved = E.load_ckpt(latest)
        if saved['config'] != config_record(cfg):
            raise ValueError('Resume configuration differs from the saved model')
        state, opt_state = saved['state'], saved['opt_state']
        start, rng = int(saved['step']), jnp.asarray(saved['rng'])
        ema = saved.get('state_ema') if a.ema > 0 else None
        with (out / 'resumes.txt').open('a') as handle:
            handle.write(f'{start}\n')
    if start >= a.steps:
        raise ValueError('Requested endpoint is not later than the saved checkpoint')
    n_dev = jax.local_device_count() if a.dp else 1
    if a.batch % n_dev:
        raise ValueError('Global batch size must be divisible by the local device count')
    record = dict(config=config_record(cfg), training=settings, schedule_budget=budget,
                  smoke=args.smoke, backend=jax.default_backend(), devices=n_dev,
                  jax_version=jax.__version__, resume_from=start,
                  n_params_bulk=M.count_params(state['model']), data=str(args.data))
    (out / 'config.json').write_text(json.dumps(record, indent=2)+'\n')
    engine.run_sot(a, cfg, state, opt, opt_state, sched, start, rng, dev,
                   n_tasks, val, out, latest, ema, n_dev)


if __name__ == '__main__':
    main()
