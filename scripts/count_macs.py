"""Recount dense inference MACs for the released ladder and official SE-RRM.

Run with NumPy, PyTorch, PyYAML, einops and pydantic installed:
  python scripts/count_macs.py --se-rrm-source /path/to/SE-RRM
The source checkout must be at SE_COMMIT below. No pretrained SE-RRM weights
or test puzzles are needed: its randomly initialized official module is executed
once to verify operation shapes and recurrence counts, not accuracy or speed.

One scalar multiply-accumulate is one MAC. Count dense linear projections and
attention score/value contractions, including computed masked entries and every
outer-step readout. Exclude nonlinearities, normalization, rotary arithmetic,
softmax, elementwise operations and memory traffic. Include our auxiliary-head
projection even when unused by fixed-depth inference. This is an architectural
arithmetic count, not measured latency or a compiler's total-FLOP estimate.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT
SE_COMMIT = '59ff163407fe217e5ddf44da520b67459fe3f4f9'
SE_URL = 'https://github.com/ml-jku/SE-RRM'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def size(tree):
    if isinstance(tree, dict):
        return sum(size(x) for x in tree.values())
    if isinstance(tree, (tuple, list)):
        return sum(size(x) for x in tree)
    return int(np.size(tree))


def count_release():
    sys.path.insert(0, str(RELEASE / 'src'))
    from recursive_reasoning.checkpoints import load_weights

    metadata = json.loads((RELEASE / 'evidence/models.json').read_text())
    rows, hashes = {}, {}
    paths = [RELEASE / x for x in (
        'evidence/models.json', 'src/recursive_reasoning/checkpoints.py',
        'src/recursive_reasoning/dec_cell.py', 'src/recursive_reasoning/trm_cell.py')]
    for name, entry in metadata.items():
        path = RELEASE / entry['checkpoint']
        paths.append(path)
        ckpt = load_weights(path)
        cfg, model = ckpt['config'], ckpt['state']['model']
        dec = model['dec']
        w, fields, positions = cfg['dec_width'], 9, 81
        assert len(dec['blocks']) == cfg['trm_layers'] == 2
        assert size(model) == entry['parameters']
        assert int(ckpt['step']) == entry['selected_step']
        parts = {}

        def add(key, value):
            parts[key] = parts.get(key, 0) + int(value)

        for block in dec['blocks']:
            if 'att_qkv' in block:
                assert block['att_qkv'].shape == (w, 3*w)
                assert block['att_o'].shape == (w, w)
                add('position_projections', fields*positions*(size(block['att_qkv']) + size(block['att_o'])))
                add('position_scores_and_values', 2*fields*positions*positions*w)
            else:
                add('position_swiglu', fields*w*size(block['mlp_t']))
            if 'fc' in block:
                add('field_value_projection', fields*positions*size(block['fc']))
            if 'attn_q' in block:
                hd = cfg['dec_attn_heads']*cfg['dec_attn_dk']
                assert block['attn_q'].shape == block['attn_k'].shape == (w, hd)
                add('field_qk_projections', fields*positions*(size(block['attn_q']) + size(block['attn_k'])))
                add('field_scores', positions*fields*fields*hd)
                add('field_values', positions*fields*fields*w)
            add('channel_swiglu', fields*positions*size(block['mlp']))
        repeats = cfg['trm_h_cycles']*(cfg['trm_l_cycles'] + 1)
        assert repeats == 21
        readout = fields*positions*size(dec['lm_head']) + size(dec['q_head']['w'])
        total = sum(parts.values())*repeats + readout
        if cfg.get('dec_token_mixer', 'mlp') == 'attn':
            channel = size(dec['blocks'][0]['mlp'])
            independent = 2*(fields*positions*(5*w*w + 2*w*hd + channel)
                             + 2*fields*positions*positions*w
                             + positions*fields*fields*(hd + w))*repeats + readout
            assert independent == total
        rows[name] = dict(parameters=size(model), selected_step=int(ckpt['step']),
                         width=w, fields=fields, positions=positions,
                         stack_applications_per_iteration=repeats,
                         per_stack_parts=parts, readout_macs=readout,
                         dense_macs_per_iteration=total,
                         accuracy_percent={d: 100*b['correct']/b['n']
                                           for d, b in entry['benchmark'].items()},
                         accuracy_source='released full-test counts in evidence/models.json')
    for path in paths:
        hashes[str(path.relative_to(ROOT))] = digest(path)
    return rows, hashes


def count_se_rrm(source):
    import torch
    import yaml

    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    assert commit == SE_COMMIT, (commit, SE_COMMIT)
    subprocess.run(['git', '-C', str(source), 'diff', '--exit-code', 'HEAD', '--'],
                   check=True, stdout=subprocess.DEVNULL)
    config = yaml.safe_load((source / 'config/arch/trm_equi.yaml').read_text())
    config.pop('name')
    config.pop('loss')
    # README's Sudoku command overrides the shared YAML defaults.
    config.update(L_cycles=6, dropout=0.2, puzzle_emb_ndim=0, add_tokens=4,
                  halt_exploration_prob=0.05)
    # Dataset metadata: 9 symbols plus PAD and blank; shape test uses batch 1.
    config.update(batch_size=1, seq_len=81, vocab_size=11, num_puzzle_identifiers=1)
    native_dtype = config['forward_dtype']
    config['forward_dtype'] = 'float32'  # CPU shape execution, no timing claim.
    sys.path.insert(0, str(source))
    from models.recursive_reasoning.trm_equi import (
        SERRM_Config, SERRM_Inner, Attention, SERRM_ReasoningModule)
    from models.layers import CastedLinear

    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = SERRM_Inner(SERRM_Config(**config)).eval()
    counts = dict(linear_macs=0, attention_macs=0, stack_calls=0)

    def linear_hook(module, args, output):
        counts['linear_macs'] += (args[0].numel() // module.weight.shape[1])*module.weight.numel()

    def attention_hook(module, args, kwargs, output):
        x = kwargs['hidden_states']
        batch, groups, length, _ = x.shape
        counts['attention_macs'] += 2*batch*groups*length*length*module.output_size

    def stack_hook(module, args, output):
        counts['stack_calls'] += 1

    for module in model.modules():
        if isinstance(module, CastedLinear):
            module.register_forward_hook(linear_hook)
        if isinstance(module, Attention):
            module.register_forward_hook(attention_hook, with_kwargs=True)
        if isinstance(module, SERRM_ReasoningModule):
            module.register_forward_hook(stack_hook)
    carry = model.reset_carry(torch.ones(1, dtype=torch.bool), model.empty_carry(1))
    batch = dict(inputs=torch.ones((1, 81), dtype=torch.int64),
                 puzzle_identifiers=torch.zeros(1, dtype=torch.int64))
    # The upstream GPU-oriented .transpose(...).view(...) assumes an SDPA
    # output layout that this CPU backend does not return with dropout enabled.
    # Copy only its layout, preserving values and all counted arithmetic.
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def layout_compatible_sdpa(*args, **kwargs):
        return sdpa(*args, **kwargs).transpose(1, 2).contiguous().transpose(1, 2)

    torch.nn.functional.scaled_dot_product_attention = layout_compatible_sdpa
    try:
        with torch.inference_mode():
            _, logits, _ = model(carry, batch)
    finally:
        torch.nn.functional.scaled_dot_product_attention = sdpa
    f, s, w = config['vocab_size'], config['seq_len'] + config['add_tokens'], config['hidden_size']
    dp, ds = config['num_heads']*config['head_dim'], config['num_heads_t']*config['head_dim_t']
    inter = model.L_level.layers[0].mlp.down_proj.weight.shape[1]
    blocks = config['L_layers']
    parts = dict(position_projections=blocks*f*s*4*w*dp,
                 position_scores_and_values=blocks*2*f*s*s*dp,
                 symbol_projections=blocks*f*s*4*w*ds,
                 symbol_scores_and_values=blocks*2*s*f*f*ds,
                 channel_swiglu=blocks*f*s*3*w*inter)
    repeats = config['H_cycles']*config['L_cycles']
    readout = f*config['seq_len']*w
    total = sum(parts.values())*repeats + readout
    assert counts['stack_calls'] == repeats == 18
    assert counts['linear_macs'] + counts['attention_macs'] == total
    assert list(logits.shape) == [1, 81, 11]
    files = ('README.md', 'config/arch/trm_equi.yaml',
             'dataset/build_sudoku_dataset.py', 'models/recursive_reasoning/trm_equi.py',
             'models/layers.py', 'models/common.py', 'models/sparse_embedding.py')
    provenance = dict(repository=SE_URL, commit=commit,
                      files={x: dict(sha256=digest(source / x),
                                     url=f'{SE_URL}/blob/{commit}/{x}') for x in files})
    row = dict(parameters=sum(p.numel() for p in model.parameters()),
               width=w, fields=f, positions=s, stack_applications_per_iteration=repeats,
               per_stack_parts=parts, readout_macs=readout, dense_macs_per_iteration=total,
               accuracy_percent={'16': 93.73, '64': 98.22},
               accuracy_source='SE-RRM v1 Table 2, RoPE2D; published, not rerun',
               paper='https://arxiv.org/html/2603.02193v1', config=config,
               verification=dict(**counts, torch_version=torch.__version__,
                                 dtype='float32', native_dtype=native_dtype,
                                 cpu_sdpa_layout_copy=True,
                                 weights='random; execution verifies arithmetic shapes only'))
    return row, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--se-rrm-source', type=Path, required=True)
    parser.add_argument('--output', type=Path,
                        default=ROOT / 'outputs/compute_comparison.json')
    args = parser.parse_args()
    models, hashes = count_release()
    reference, external = count_se_rrm(args.se_rrm_source.resolve())
    models['se_rrm_rope2d'] = reference
    for row in models.values():
        row['dense_gmacs_per_iteration'] = row['dense_macs_per_iteration']/1e9
        row['dense_tmacs_per_puzzle'] = {str(d): row['dense_macs_per_iteration']*d/1e12 for d in (16, 64)}
        row['mac_ratio_to_se_rrm_same_depth'] = row['dense_macs_per_iteration']/reference['dense_macs_per_iteration']
    hashes[str(Path(__file__).resolve().relative_to(ROOT))] = digest(Path(__file__))
    result = dict(convention=__doc__, models=models, local_sources=hashes, external_source=external)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    for name, row in models.items():
        print(f"{name}: {row['dense_gmacs_per_iteration']:.9f} GMAC/outer iteration; "
              f"{row['dense_tmacs_per_puzzle']['64']:.9f} TMAC/puzzle at D64")
    print(f'Official implementation operation counts verified; saved {args.output}')


if __name__ == '__main__':
    main()
