from __future__ import annotations
import json, sys, os
from pathlib import Path
import numpy as np
import torch
FC = Path(os.environ.get('RR_ARC_ASSETS', Path(__file__).resolve().parents[2] / 'external/arc'))
H = Path(__file__).resolve().parent
SRC = FC / 'src'
CK = FC / 'checkpoints'
DATA = FC / 'data'
DTYPE_NAME = {torch.float32: 'float32', torch.bfloat16: 'bfloat16'}

def _sys_path(*roots):
    for r in roots:
        p = str(r)
        if p not in sys.path:
            sys.path.insert(0, p)
FAMILIES = {'trm_arc1': dict(family='trm', ckpt=CK / 'trm_arc1/step_259320_arc_ag1_attn_type_h3l4', H_cycles=3, L_cycles=4, data=H.parents[1] / 'evidence/arc/model_data')}
_sys_path(H / 'arc_shims', SRC / 'TRM_alphaxiv' / 'src')

def base_name(family, name):
    if family == 'trm':
        from trm.data.build_arc_dataset import inverse_aug
        return inverse_aug(name)[0]
    parts = name.rsplit('_', 2)
    return parts[0] if len(parts) == 3 and parts[1][:1] == 't' and parts[1][1:].isdigit() else name

class ArcFieldModel:

    def __init__(self, tag, inner, cfg, device, dtype, data_dir, family='trm'):
        self.tag, self.inner, self.cfg, self.device, self.dtype, self.family = (tag, inner, cfg, device, dtype, family)
        self.P = inner.puzzle_emb_len
        self.hid = cfg['hidden_size']
        self.seq = cfg['seq_len'] + self.P
        self.data_dir = Path(data_dir)
        self._test = None
        self._ids = None
        self._puzzles = None

    def _load_data(self):
        if self._test is not None:
            return
        d = self.data_dir / 'test'
        if (self.data_dir / 'canonical.npz').exists():
            with np.load(self.data_dir / 'canonical.npz', allow_pickle=False) as z:
                self._test = {k: z[k] for k in z.files}
        else:
            self._test = {k: np.load(d / f'all__{k}.npy', mmap_mode='r' if k in ('inputs', 'labels') else None) for k in ('inputs', 'labels', 'puzzle_identifiers', 'puzzle_indices', 'group_indices')}
        self._ids = json.load(open(self.data_dir / 'identifiers.json'))
        if isinstance(self._ids, dict):
            self._ids = {int(k): v for k, v in self._ids.items()}
        self._puzzles = json.load(open(self.data_dir / 'test_puzzles.json'))

    @property
    def test_puzzles(self):
        self._load_data()
        return self._puzzles

    def dataset(self, split='test', canonical=True, tasks=None, n_aug=0):
        assert split == 'test', 'only their test split is materialised as rows (train pairs come from demos())'
        self._load_data()
        from trm.evaluation.arc import _crop_np
        T = self._test
        pidx, gidx, pids = (T['puzzle_indices'], T['group_indices'], T['puzzle_identifiers'])
        keep = None if tasks is None else set(tasks)
        rows = []
        for g in range(len(gidx) - 1):
            p0, p1 = (int(gidx[g]), int(gidx[g + 1]))
            name = self._ids[int(pids[p0])]
            assert base_name(self.family, name) == name, ('the first puzzle of a group must be the identity augmentation', name)
            if keep is not None and name not in keep:
                continue
            puzzles = [p0] if canonical else list(range(p0, p1 if n_aug == 0 else min(p1, p0 + 1 + n_aug)))
            for p in puzzles:
                aug_name = self._ids[int(pids[p])]
                orig = base_name(self.family, aug_name)
                assert orig == name, (orig, name)
                for e in range(int(pidx[p]), int(pidx[p + 1])):
                    x = np.asarray(T['inputs'][e])
                    y = np.asarray(T['labels'][e])
                    rows.append(dict(task=name, test_idx=e - int(pidx[p]), aug_id=p - p0, aug_name=aug_name, inputs=x, labels=y, puzzle_identifier=int(pids[p]), inp=_crop_np(x), gt=_crop_np(y), example_index=e))
        return rows

    def demos(self, task):
        self._load_data()
        from trm.data.build_arc_dataset import np_grid_to_seq_translational_augment, arc_grid_to_np
        T = self._test
        pidx, gidx, pids = (T['puzzle_indices'], T['group_indices'], T['puzzle_identifiers'])
        ident = {self._ids[int(pids[int(gidx[g])])]: int(pids[int(gidx[g])]) for g in range(len(gidx) - 1)}
        rows = []
        for i, pair in enumerate(self._puzzles[task]['train']):
            inp, out = (arc_grid_to_np(pair['input']), arc_grid_to_np(pair['output']))
            x, y = np_grid_to_seq_translational_augment(inp, out, do_translation=False)
            rows.append(dict(task=task, test_idx=i, aug_id=0, aug_name=task, inputs=x.astype(np.uint8), labels=y.astype(np.uint8), puzzle_identifier=ident[task], inp=inp, gt=out, demo=True))
        return rows

    def batch(self, rows):
        x = torch.as_tensor(np.stack([r['inputs'] for r in rows]).astype(np.int32), device=self.device)
        pid = torch.as_tensor(np.asarray([r['puzzle_identifier'] for r in rows], dtype=np.int32), device=self.device)
        return {'inputs': x, 'puzzle_identifiers': pid}

    def labels(self, rows):
        return torch.as_tensor(np.stack([r['labels'] for r in rows]).astype(np.int64), device=self.device)

    def init_state(self, B, mode='fixed', std=1.0, gen=None):
        shape = (B, self.seq, self.hid)
        if mode == 'fixed':
            zH = self.H_init.to(self.dtype).expand(shape).clone()
            zL = self.L_init.to(self.dtype).expand(shape).clone()
        elif mode == 'random':
            zH = torch.randn(shape, generator=gen, device='cpu').to(self.device, self.dtype) * std
            zL = torch.randn(shape, generator=gen, device='cpu').to(self.device, self.dtype) * std
        else:
            raise ValueError(mode)
        return (zH, zL)

    def decode(self, logits):
        from trm.evaluation.arc import _crop_np
        pred = logits.argmax(-1).to(torch.int32).cpu().numpy()
        return [_crop_np(p) for p in pred]

    @staticmethod
    def exact(pred_grid, gt_grid):
        return pred_grid.shape == gt_grid.shape and bool(np.array_equal(pred_grid, gt_grid))

    @staticmethod
    def token_exact(logits, labels):
        mask = labels != 0
        return ((logits.argmax(-1) == labels) | ~mask).all(-1)

def _build_inner(cfg_extra, device, dtype, ckpt, num_ids):
    _sys_path(H / 'arc_shims', SRC / 'TRM_alphaxiv' / 'src')
    import mps_patches
    mps_patches.patch_trm_layers()
    from omegaconf import OmegaConf
    from trm.models.architectures.trm import TinyRecursiveReasoningModel_ACTV1_Inner, TinyRecursiveReasoningModel_ACTV1Config
    arch = OmegaConf.to_container(OmegaConf.load(SRC / 'TRM_alphaxiv' / 'config' / 'arch' / 'trm.yaml'), resolve=True)
    cfg = {k: v for k, v in arch.items() if k not in ('name', 'loss')}
    cfg.update(batch_size=1, seq_len=900, vocab_size=12, num_puzzle_identifiers=num_ids, forward_dtype=DTYPE_NAME[dtype])
    cfg.update(cfg_extra)
    inner = TinyRecursiveReasoningModel_ACTV1_Inner(TinyRecursiveReasoningModel_ACTV1Config(**cfg))
    sd = torch.load(ckpt, map_location='cpu', weights_only=True)
    sd = {k.replace('_orig_mod.', '').replace('model.inner.', ''): v for k, v in sd.items()}
    assert sd['puzzle_emb.weights'].shape[0] == num_ids, (sd['puzzle_emb.weights'].shape, num_ids)
    missing, unexpected = inner.load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    assert all((m.startswith('puzzle_emb.local') for m in missing)), missing
    inner.to(device).eval()
    return (inner, cfg)

def load_trm_arc(tag, device, dtype, L_cycles=None, data=None):
    fam = FAMILIES[tag]
    data_dir = Path(data) if data else fam['data']
    meta = json.load(open(data_dir / 'test' / 'dataset.json'))
    inner, cfg = _build_inner(dict(H_cycles=fam['H_cycles'], L_cycles=L_cycles or fam['L_cycles']), device, dtype, fam['ckpt'], meta['num_puzzle_identifiers'])
    m = ArcFieldModel(tag, inner, cfg, device, dtype, data_dir)
    m.H_init, m.L_init = (inner.H_init.detach(), inner.L_init.detach())
    m.embed = lambda x, pid: inner._input_embeddings(x, pid)
    cos_sin = inner.rotary_emb() if hasattr(inner, 'rotary_emb') else None

    def step(st, batch):
        zH, zL = st
        with torch.no_grad():
            emb = inner._input_embeddings(batch['inputs'], batch['puzzle_identifiers'])
            for _h in range(cfg['H_cycles']):
                for _l in range(cfg['L_cycles']):
                    zL = inner.L_level(zL, zH + emb, cos_sin=cos_sin)
                zH = inner.L_level(zH, zL, cos_sin=cos_sin)
            out = inner.lm_head(zH)[:, inner.puzzle_emb_len:]
            q = inner.q_head(zH[:, 0]).float()
        return ((zH, zL), out, q[..., 0])
    m.step = step
    return m

def load(tag, device='cpu', dtype=torch.float32, **kw):
    if tag not in FAMILIES:
        raise KeyError(tag)
    return load_trm_arc(tag, torch.device(device), dtype, **kw)

def count_params(m):
    return sum((p.numel() for p in m.inner.parameters())) + sum((b.numel() for n, b in m.inner.named_buffers() if n == 'puzzle_emb.weights'))
