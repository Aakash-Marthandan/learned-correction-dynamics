#!/usr/bin/env python3
"""Bounded TRM depth/breadth extension; preserve every decoded prediction.

No training, downloads, source edits, or answer-dependent selection of queries.
The full population receives the fixed start. Eight fresh Gaussian starts are
examined on the same 40-query, seed-20260921 sample as the earlier ARC pilots.
This is a diagnostic, not augmentation-voted ARC benchmark reproduction.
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
DATA = ROOT / "evidence/arc/model_data"


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--depth", type=int, default=64)
    ap.add_argument("--n-start-queries", type=int, default=40)
    ap.add_argument("--starts", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    assert a.depth >= 16 and a.starts > 0
    assert torch.backends.mps.is_available(), "MPS unavailable; no inference performed"
    a.out.mkdir(parents=True, exist_ok=False)
    assets = Path(os.environ.get("RR_ARC_ASSETS", ROOT / "external/arc"))
    adapter = ROOT / "adapters/arc"
    source = assets / "src/TRM_alphaxiv"
    checkpoint = assets / "checkpoints/trm_arc1/step_259320_arc_ag1_attn_type_h3l4"
    os.environ["RR_ARC_ASSETS"] = str(assets)
    sys.path.insert(0, str(adapter))
    import field_models_arc as FA
    from trm.evaluation.arc import _crop_np

    torch.set_num_threads(4)
    torch.manual_seed(20260921)
    FA.FAMILIES["trm_arc1"]["ckpt"] = checkpoint
    m = FA.load("trm_arc1", "mps", torch.float32)
    rows = m.dataset()
    assert len(rows) == 419
    pick = np.sort(np.random.default_rng(20260921).choice(len(rows), a.n_start_queries, replace=False))
    old_path = ROOT / "evidence/arc/cold.jsonl"
    old = {(r["task"], r["test_idx"]): r for r in map(json.loads, old_path.read_text().splitlines())}
    files = [Path(__file__), checkpoint, old_path, *DATA.glob("*.json"), DATA / "canonical.npz", DATA / "test/dataset.json"]
    files += list(adapter.rglob("*.py")) + list((source / "src/trm").rglob("*.py"))
    files += list((source / "config").rglob("*.yaml"))
    protocol = dict(status="diagnostic; scientific review required", model="alphaXiv TRM ARC1 h3l4",
                    args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                    dtype="float32", device="mps", torch=torch.__version__, numpy=np.__version__,
                    config=m.cfg, source_commit=subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip(),
                    source_sha256={str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f): sha(f) for f in files},
                    full_row_keys=[[r["task"], r["test_idx"]] for r in rows], restart_indices=pick.tolist(),
                    initialization="fixed: released H/L constants; restarts: independent standard Gaussian H/L tensors generated on CPU",
                    seed_rule="per query/draw: 202609210000 + canonical_row_index * 100 + draw; fresh bank, not the archived k8 bank",
                    measurements="cropped-grid exactness, prediction tokens, Q, mean absolute slow-state update at every step",
                    halting="forced fixed horizon, Q recorded but not used to stop",
                    limitations=["Identity view; test-task demonstrations were available during checkpoint training",
                                 "Restart evidence is limited to the fixed 40-query sample; full-population evidence covers only the fixed start",
                                 "Outer steps are not equal-cost comparisons with FPRM; finite persistence is not latent convergence"],
                    hypotheses=["D17-64 may discover answers absent from D1-16 or lose earlier successes",
                                "Intermediate restart outputs may contain answers missed by endpoint-only coverage",
                                "Residual or Q selection may fail despite available correct candidates"])
    write_json(a.out / "protocol.json", protocol)
    (a.out / "runner.py").write_bytes(Path(__file__).read_bytes())
    started = time.time()
    records = []

    def rollout(rr, indices, draw):
        batch = m.batch(rr)
        if draw is None:
            state = m.init_state(len(rr))
        else:
            states = [m.init_state(1, "random", gen=torch.Generator().manual_seed(202609210000 + int(i) * 100 + draw)) for i in indices]
            state = tuple(torch.cat([s[j] for s in states], 0) for j in (0, 1))
        tokens, exact, residual, q_values = [], [], [], []
        for _ in range(a.depth):
            previous = state[0]
            state, logits, q = m.step(state, batch)
            pred = logits.argmax(-1).cpu().numpy().astype(np.uint8)
            tokens.append(pred)
            exact.append([m.exact(_crop_np(p), r["gt"]) for p, r in zip(pred, rr)])
            residual.append((state[0] - previous).abs().mean((1, 2)).cpu().numpy())
            q_values.append(q.cpu().numpy())
        return dict(tokens=np.stack(tokens, 1), exact=np.asarray(exact, dtype=bool).T,
                    residual=np.stack(residual, 1), q=np.stack(q_values, 1))

    with torch.inference_mode(), (a.out / "rows.jsonl").open("x") as log:
        arms = [("fixed", np.arange(len(rows)), [None]), ("random", pick, list(range(a.starts)))]
        for arm, indices, draws in arms:
            for b in range(0, len(indices), a.batch):
                ii = indices[b:b+a.batch]
                rr = [rows[int(i)] for i in ii]
                for draw in draws:
                    values = rollout(rr, ii, draw)
                    filename = f"{arm}_batch{b:03d}_draw{draw if draw is not None else 0:02d}.npz"
                    np.savez_compressed(a.out / filename, indices=ii, **values)
                    for j, (idx, r) in enumerate(zip(ii, rr)):
                        rec = dict(arm=arm, draw=draw, row_index=int(idx), task=r["task"], test_idx=r["test_idx"],
                                   puzzle_identifier=r["puzzle_identifier"], artifact=filename,
                                   exact_by_step=values["exact"][j].tolist(), residual_by_step=values["residual"][j].tolist(),
                                   q_by_step=values["q"][j].tolist())
                        if arm == "fixed":
                            rec["archived_D16_correctness_disagreements"] = int(np.count_nonzero(values["exact"][j, :16] != old[(r["task"], r["test_idx"])]["exact_by_step"]))
                        records.append(rec)
                        log.write(json.dumps(rec, allow_nan=False) + "\n")
                    log.flush()
                    progress = dict(arm=arm, completed_queries=b+len(rr), total_queries=len(indices), draw=draw,
                                    wall_seconds=round(time.time()-started, 1), records=len(records))
                    write_json(a.out / "progress.json", progress)
                    print(json.dumps(progress), flush=True)
    fixed = np.array([r["exact_by_step"] for r in records if r["arm"] == "fixed"])
    summary = dict(status="complete; independent saved-prediction recount and scientific review pending", n_fixed=len(fixed),
                   fixed_correct_by_step=fixed.sum(0).tolist(), fixed_ever_correct=int(fixed.any(1).sum()),
                   new_fixed_discoveries_after_D16=int((~fixed[:, :16].any(1) & fixed[:, 16:].any(1)).sum()),
                   archived_D16_correctness_disagreements=sum(r.get("archived_D16_correctness_disagreements", 0) for r in records),
                   n_restart_queries=len(pick), starts=a.starts, wall_seconds=time.time()-started)
    write_json(a.out / "summary.json", summary)
    write_json(a.out / "output_sha256.json", {f.name: sha(f) for f in sorted(a.out.iterdir()) if f.is_file()})
    print("DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
