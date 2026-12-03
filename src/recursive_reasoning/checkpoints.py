"""Load and write the release's array-only checkpoints without executing pickle data."""
import json
import numpy as np

FORMAT = 'recursive-reasoning-weights-v1'


def save_weights(path, state, config, step, weights='ema', source_sha256=None):
    """Write a weight tree (nested dicts, lists and tuples of arrays) in the release format.
    Arrays are stored as a0000, a0001, ... in tree order, followed by a JSON 'metadata' entry."""
    arrays = {}

    def encode(node):
        if isinstance(node, dict):
            return {'dict': [[k, encode(v)] for k, v in node.items()]}
        if isinstance(node, list):
            return {'list': [encode(v) for v in node]}
        if isinstance(node, tuple):
            return {'tuple': [encode(v) for v in node]}
        name = f'a{len(arrays):04d}'
        arrays[name] = np.asarray(node)
        return {'array': name}
    tree = encode(state)
    meta = dict(format=FORMAT, config=config, step=int(step), weights=weights, tree=tree, source_sha256=source_sha256)
    np.savez(path, **arrays, metadata=np.array(json.dumps(meta)))
    return len(arrays)


def load_weights(path):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive['metadata']))
        if meta.get('format') != 'recursive-reasoning-weights-v1':
            raise ValueError('Unsupported checkpoint format')

        def unpack(node):
            if set(node) == {'array'}:
                return archive[node['array']].copy()
            if set(node) == {'dict'}:
                return {key: unpack(value) for key, value in node['dict']}
            if set(node) == {'list'}:
                return [unpack(value) for value in node['list']]
            if set(node) == {'tuple'}:
                return tuple(unpack(value) for value in node['tuple'])
            raise ValueError('Invalid checkpoint tree')

        state = unpack(meta['tree'])
    return dict(state=state, state_ema=state, config=meta['config'],
                step=meta['step'], released_weights=meta['weights'])
