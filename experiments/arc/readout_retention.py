#!/usr/bin/env python3
"""Exploratory, label-informed TRM readout correction; never benchmark inference.

Run from any directory with the existing ARC torch environment. No training or
downloads. The original checkpoint/source/data are read-only. A protocol is
written before inference. Default: 40 queries sampled before observing outcomes,
16 natural updates, then three branches of 8 updates, with no reclamping.

Intervention: at each wrong token, swap the predicted and target class logits.
Apply the minimum-L2 change realizing those *specified logits* using the linear
readout's pseudoinverse. This is not the minimum perturbation needed merely to
change the argmax, or a validated inverse of the model's semantic representation.
Leave task-prefix states, the readout nullspace and initially correct tokens
unchanged. A naturally grid-correct query is left wholly unchanged, including
padding. Evaluate preserved and reset fast-state companions separately.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]



def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=Path(os.environ.get("RR_ARC_ASSETS", ROOT / "external/arc")))
    p.add_argument("--checkpoint", type=Path, default=Path(os.environ.get("RR_ARC_ASSETS", ROOT / "external/arc")) / "checkpoints/trm_arc1/step_259320_arc_ag1_attn_type_h3l4")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "mps"], default="mps")
    p.add_argument("--n", type=int, default=40)
    p.add_argument("--depth", type=int, default=16)
    p.add_argument("--horizon", type=int, default=8)
    p.add_argument("--seed", type=int, default=20260921)
    p.add_argument("--batch", type=int, default=8)
    a = p.parse_args()
    if a.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not visible to this process; no inference performed")
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "protocol.json").exists():
        raise FileExistsError("Use a fresh output directory; do not overwrite a run")
    os.environ["RR_ARC_ASSETS"] = str(a.assets.resolve())
    adapter = ROOT / "adapters/arc"
    sys.path.insert(0, str(adapter))
    import field_models_arc as FA
    from trm.evaluation.arc import _crop_np

    FA.FAMILIES["trm_arc1"]["ckpt"] = a.checkpoint
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    started = time.time()
    m = FA.load("trm_arc1", a.device, torch.float32)
    all_rows = m.dataset()
    indices = np.sort(np.random.default_rng(a.seed).choice(len(all_rows), a.n, replace=False))
    rows = [all_rows[int(i)] for i in indices]
    source = a.assets / "src/TRM_alphaxiv"
    files = [Path(__file__), adapter / "field_models_arc.py", adapter / "arc_shims/mps_patches.py",
             source / "src/trm/models/architectures/trm.py", source / "src/trm/models/layers.py",
             source / "src/trm/models/sparse_embedding.py", source / "src/trm/evaluation/arc.py",
             ROOT / "evidence/arc/model_data/canonical.npz", a.checkpoint]
    protocol = dict(model="alphaXiv TRM ARC-AGI-1 h3l4", exploratory=True,
                    args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                    torch=torch.__version__, numpy=np.__version__, dtype="float32", config=m.cfg,
                    source_commit=subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip(),
                    source_hashes={str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f): sha256(f) for f in files},
                    population=419, query_indices=indices.tolist(), row_keys=[[r["task"], r["test_idx"]] for r in rows],
                    branches=["untouched", "corrected_preserve_fast", "corrected_reset_fast"],
                    injection="one-time minimum-norm realization of predicted/target logit swaps at D; no edit to already grid-correct rows; PAD/EOS included otherwise",
                    retention="all H subsequent cropped grids exact, after verified exact readout at intervention time",
                    limitation="readout correctness does not validate a semantic answer encoding; negative retention cannot establish absent rules or fixed points")
    (a.out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print("PROTOCOL", json.dumps({k: protocol[k] for k in ["row_keys", "branches", "retention"]}), flush=True)

    W = m.inner.lm_head.weight.detach().cpu().double()
    assert W.shape[0] == 12 and int(torch.linalg.matrix_rank(W)) == 12
    # A row delta in logits multiplies this [vocab, hidden] right inverse.
    right_inverse = torch.linalg.pinv(W).T
    assert torch.allclose(right_inverse @ W.T, torch.eye(12, dtype=torch.float64), atol=1e-10)
    hist = {k: [] for k in ["natural", "untouched", "corrected_preserve_fast", "corrected_reset_fast", "injected_tokens"]}
    recs = []

    def exact_tokens(tokens, rr):
        return [m.exact(_crop_np(v), r["gt"]) for v, r in zip(tokens, rr)]

    def roll(state, rr, depth):
        batch = m.batch(rr)
        tokens = []
        for _ in range(depth):
            state, logits, _q = m.step(state, batch)
            tokens.append(logits.argmax(-1).cpu().numpy().astype(np.uint8))
        return state, np.stack(tokens, axis=1)

    with torch.inference_mode():
        for b0 in range(0, a.n, a.batch):
            rr = rows[b0:b0 + a.batch]
            natural, seq = roll(m.init_state(len(rr)), rr, a.depth)
            hist["natural"].append(seq)
            base_exact = exact_tokens(seq[:, -1], rr)
            labels = m.labels(rr).cpu()
            zH, zL = natural
            z = zH[:, m.P:].detach().cpu().double()
            logits = z @ W.T
            assert np.array_equal(logits.argmax(-1).numpy(), seq[:, -1])
            target = logits.clone()
            pred = logits.argmax(-1)
            changed = pred != labels
            changed[torch.as_tensor(base_exact)] = False
            bi, ti = torch.where(changed)
            target[bi, ti, labels[bi, ti]] = logits[bi, ti, pred[bi, ti]]
            target[bi, ti, pred[bi, ti]] = logits[bi, ti, labels[bi, ti]]
            delta = (target - logits) @ right_inverse
            assert float((delta @ W.T - (target - logits)).abs().max()) < 1e-8
            # Zero-change self-reconstruction is exact; this avoids a projection
            # that would discard the natural state's readout-nullspace component.
            assert torch.count_nonzero((logits - logits) @ right_inverse) == 0
            corrected = zH.clone()
            corrected[:, m.P:] += delta.to(device=m.device, dtype=m.dtype)
            injected_tokens = m.inner.lm_head(corrected)[:, m.P:].argmax(-1).cpu().numpy().astype(np.uint8)
            assert all(exact_tokens(injected_tokens, rr)), "readout intervention failed validation"
            assert torch.equal(corrected[:, :m.P], zH[:, :m.P])
            for i, ok in enumerate(base_exact):
                if ok:
                    assert torch.equal(corrected[i], zH[i])
            hist["injected_tokens"].append(injected_tokens)
            branch_seqs = {}
            branches = {"untouched": natural,
                        "corrected_preserve_fast": (corrected, zL),
                        "corrected_reset_fast": (corrected, m.init_state(len(rr))[1])}
            for name, state in branches.items():
                _, branch_seq = roll(state, rr, a.horizon)
                hist[name].append(branch_seq)
                branch_seqs[name] = branch_seq
            for i, r in enumerate(rr):
                exact_by_branch = {name: [m.exact(_crop_np(v), r["gt"]) for v in seq_i[i]] for name, seq_i in branch_seqs.items()}
                if base_exact[i]:
                    assert np.array_equal(branch_seqs["untouched"][i], branch_seqs["corrected_preserve_fast"][i])
                recs.append(dict(task=r["task"], test_idx=r["test_idx"], natural_exact=[m.exact(_crop_np(v), r["gt"]) for v in seq[i]],
                                 baseline_exact=base_exact[i], injected_exact=True, changed_tokens=int(changed[i].sum()),
                                 delta_rms=float(delta[i].square().mean().sqrt()), state_rms=float(z[i].square().mean().sqrt()),
                                 exact_by_branch=exact_by_branch))
            (a.out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
            print(f"{len(recs)}/{a.n} queries; {time.time() - started:.1f}s", flush=True)
    np.savez_compressed(a.out / "predictions.npz", **{name: np.concatenate(v) for name, v in hist.items()}, indices=indices)
    archived = {(r["task"], r["test_idx"]): r for r in map(json.loads, (ROOT / "evidence/arc/cold.jsonl").read_text().splitlines())}
    summary = dict(n=len(recs), baseline_correct=sum(r["baseline_exact"] for r in recs),
                   archive_all_steps_exact_match=sum(r["natural_exact"] == archived[(r["task"], r["test_idx"])]["exact_by_step"][:a.depth] for r in recs),
                   branches={}, wall_seconds=time.time() - started)
    for name in branches:
        summary["branches"][name] = {"correct_by_step": [sum(r["exact_by_branch"][name][t] for r in recs) for t in range(a.horizon)],
                                      "all_steps_correct": sum(all(r["exact_by_branch"][name]) for r in recs),
                                      "all_steps_correct_given_baseline_wrong": sum(all(r["exact_by_branch"][name]) and not r["baseline_exact"] for r in recs),
                                      "terminal_correct_given_baseline_wrong": sum(r["exact_by_branch"][name][-1] and not r["baseline_exact"] for r in recs)}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
