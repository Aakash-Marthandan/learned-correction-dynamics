"""Parameter counts reported in Section 2 and Appendix A.2: totals and the width-128 breakdown."""
import json
from pathlib import Path

import numpy as np
import pytest

from recursive_reasoning.checkpoints import load_weights

ROOT = Path(__file__).resolve().parents[1]
MODELS = json.loads((ROOT / 'evidence/models.json').read_text())


def groups(name):
    """Learned parameters by component; the unused task table is excluded."""
    model = load_weights(ROOT / 'checkpoints' / f'{name}.npz')['state']['model']
    dec = model['dec']
    size = lambda *arrays: int(sum(np.asarray(a).size for a in arrays))
    out = dict(channel_mlp=0, spatial_attention=0, cross_field_attention=0)
    for block in dec['blocks']:
        if 'mlp' in block:
            out['channel_mlp'] += size(*block['mlp'].values())
        if 'att_qkv' in block:
            out['spatial_attention'] += size(block['att_qkv'], block['att_o'])
        if 'attn_q' in block:
            out['cross_field_attention'] += size(block['attn_q'], block['attn_k'], block['fc'])
    counted = sum(out.values())
    every = size(*(leaf for leaf in _leaves(model)))
    out['other'] = every - counted
    out['total'] = every
    return out


def _leaves(tree):
    if isinstance(tree, dict):
        for value in tree.values():
            yield from _leaves(value)
    elif isinstance(tree, (list, tuple)):
        for value in tree:
            yield from _leaves(value)
    else:
        yield tree


def test_width_128_breakdown():
    # "Of its 623,365 learned parameters, 393,216 belong to the channel MLPs, 131,072 to
    # spatial attention and 98,304 to cross-field attention. Embeddings, readouts and
    # auxiliary scalars account for the remaining 773 (excluding the unused task table)."
    assert groups('attention_128') == dict(channel_mlp=393216, spatial_attention=131072,
                                           cross_field_attention=98304, other=773, total=623365)


@pytest.mark.parametrize('name', sorted(MODELS))
def test_totals_match_the_model_record(name):
    assert groups(name)['total'] == MODELS[name]['parameters']
