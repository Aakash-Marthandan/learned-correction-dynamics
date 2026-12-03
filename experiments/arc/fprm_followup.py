#!/usr/bin/env python3
"""FPRM protocol sensitivity and task-conditioning control, not benchmark reproduction.

Use the pilot's predetermined queries, batches and seeds. Retain all prediction
tokens and solver observables. Preserve upstream files; vary only the patience
improvement margin in memory. The task-ID map remains reconstructed, not certified
by the checkpoint author. A negative control tests conditioning, not provenance.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time
import types

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "evidence/arc/fprm_release"
EXTERNAL = Path(os.environ.get("RR_FPRM_ASSETS", ROOT / "external/fprm"))
SOURCE = EXTERNAL / "source"
PILOT = ROOT / "evidence/arc/followups/fprm_arc1_pilot_20260921_v2"
DATA = ROOT / "evidence/arc/model_data"


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    assert torch.backends.mps.is_available(), "MPS unavailable; no inference performed"
    a.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    os.environ["RR_ARC_ASSETS"] = str(Path(os.environ.get("RR_ARC_ASSETS", ROOT / "external/arc")))
    adapter = ROOT / "adapters/arc"
    sys.path.insert(0, str(adapter))
    sys.path.insert(0, str(SOURCE))
    import field_models_arc as FA
    from trm.evaluation.arc import _crop_np
    from models.fixed_point_reasoning.fprm_config import FPRMConfig
    from models.fixed_point_reasoning import model_utils

    class ReleasedConfig(FPRMConfig):
        disable_q_head: bool = False
        n_decode_steps: int = 0

    alias = types.ModuleType("models.fixed_point_reasoning.fp_trm_config")
    alias.FPTRMConfig = ReleasedConfig
    sys.modules[alias.__name__] = alias
    spec = importlib.util.spec_from_file_location("models.fixed_point_reasoning.fp_trm_singlez", ASSETS / "fp_trm_singlez.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    import models.layers as layers

    def sdpa(query, key, value, **kw):
        result = torch.nn.functional.scaled_dot_product_attention(query, key, value, **kw)
        return result.transpose(1, 2).contiguous().transpose(1, 2)

    layers.scaled_dot_product_attention = sdpa
    meta = json.loads((DATA / "test/dataset.json").read_text())
    cfg = {k: v for k, v in yaml.safe_load((ASSETS / "all_config.yaml").read_text())["arch"].items() if k not in ("name", "loss")}
    cfg.update(batch_size=8, seq_len=900, vocab_size=12, num_puzzle_identifiers=meta["num_puzzle_identifiers"], forward_dtype="float32")
    assert sha(EXTERNAL / "step_518071") == "def6b01ca20982c63b9c319ecd6c8b8afd9e79dc6ba79cf4de3162488d1d36c6"
    assert subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip() == "1f266ec8cadbc0578dedbae5a760cf3829c95e48"
    model = module.FPTinyRecursiveReasoningModelSingleZ_ACTV1(cfg)
    weights = torch.load(EXTERNAL / "step_518071", map_location="cpu", weights_only=True)
    weights = {k.replace("_orig_mod.", "").removeprefix("model."): v for k, v in weights.items()}
    assert weights["inner.puzzle_emb.weights"].shape[0] == meta["num_puzzle_identifiers"]
    missing, unexpected = model.load_state_dict(weights, strict=False)
    assert not unexpected
    assert all(k.startswith("inner.puzzle_emb.local") or k.endswith(".mask") for k in missing)
    assert all(bool((model.get_buffer(k) == 1).all()) for k in missing if k.endswith(".mask"))
    del weights
    model.to("mps").eval()
    model.set_num_iters()
    m = FA.ArcFieldModel("fprm_arc1", model.inner, model.config.model_dump(), torch.device("mps"), torch.float32, DATA)
    all_rows = m.dataset()
    pick = np.sort(np.random.default_rng(20260921).choice(len(all_rows), 40, replace=False))
    rows = [all_rows[int(i)] for i in pick]
    pilot_protocol = json.loads((PILOT / "protocol.json").read_text())
    assert [[r["task"], r["test_idx"]] for r in rows] == pilot_protocol["row_keys"]
    tasks = list(dict.fromkeys(r["task"] for r in rows))
    demos = [r for task in tasks for r in m.demos(task)]
    assert len(demos) == 150
    identity = {r["task"]: r["puzzle_identifier"] for r in rows}
    # Label-independent cyclic reassignment, without fixed points. Every donor
    # is an identity-augmentation ID from a different selected evaluation task.
    deranged = {task: identity[tasks[(i+1) % len(tasks)]] for i, task in enumerate(tasks)}
    assert all(identity[t] != deranged[t] for t in tasks)
    original_step = model_utils.FixedPointOptimizer.step
    step_source = textwrap.dedent(inspect.getsource(original_step))
    old = "improved = residues < state['best_residues'] - 1e-2"
    assert step_source.count(old) == 1
    changed_step_source = step_source.replace(old, "improved = residues < state['best_residues']")
    namespace = {}
    exec(compile(changed_step_source, "<declared-margin-zero-intervention>", "exec"), vars(model_utils), namespace)
    changed_step = namespace["step"]
    (a.out / "solver_margin_zero.py").write_text(changed_step_source)
    (a.out / "runner.py").write_bytes(Path(__file__).read_bytes())
    plans = [("release_margin001", "queries", rows, 4), ("release_margin001", "demonstrations", demos, 1),
             ("strict_margin000", "queries", rows, 4), ("strict_margin000", "demonstrations", demos, 1),
             ("release_margin001_deranged_ids", "demonstrations", demos, 1)]
    files = [Path(__file__), EXTERNAL / "step_518071", ASSETS / "fp_trm_singlez.py", ASSETS / "all_config.yaml",
             ASSETS / "hub_manifest.json", PILOT / "protocol.json", PILOT / "queries.jsonl", PILOT / "demonstrations.jsonl",
             DATA / "canonical.npz", DATA / "test/dataset.json", *DATA.glob("*.json")]
    files += list((SOURCE / "models").rglob("*.py")) + list((SOURCE / "dataset").rglob("*.py"))
    files += list(adapter.rglob("*.py"))
    trm_source = Path(os.environ.get("RR_ARC_ASSETS", ROOT / "external/arc")) / "src/TRM_alphaxiv"
    files += [trm_source / "src/trm/evaluation/arc.py", trm_source / "src/trm/data/build_arc_dataset.py", trm_source / "src/trm/data/common.py"]
    protocol = dict(status="diagnostic; task-ID provenance remains unresolved; not admitted to manuscript",
                    model="FPRM ARC1 final EMA step_518071", dtype="float32", device="mps", batch=8,
                    torch=torch.__version__, numpy=np.__version__, config=model.config.model_dump(),
                    dependency_commit=subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip(),
                    hub_revision=json.loads((ASSETS / "hub_manifest.json").read_text())["sha"],
                    source_sha256={str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else str(f): sha(f) for f in files}, nonlearned_missing_keys=missing,
                    plans=[dict(arm=arm, split=split, n=len(rr), draws=k) for arm, split, rr, k in plans],
                    query_indices=pick.tolist(), query_keys=[[r["task"], r["test_idx"]] for r in rows],
                    demonstration_keys=[[r["task"], r["test_idx"]] for r in demos],
                    task_ids=identity, deranged_task_ids=deranged,
                    seed_rule="queries: 20260921 + batch_offset*100 + draw; demonstrations: 30260921 + batch_offset; identical seeds across arms",
                    solver_intervention="Only patience improvement margin changes from 0.01 to 0.0; decay remains 0.9, patience 5, threshold 0.1",
                    release_history="0.01 appears in initial code commit 9e0ebf3 (June 21); removed in 68e118c (June 24). Paper Algorithm 1 uses strict improvement without margin.",
                    halting="Released wrapper: batch-max proposal residual <0.1 OR batch-max damping step <1e-3 OR 1000 iterations",
                    residual="Maximum across tokens of infinity-norm proposal difference divided by proposal infinity norm plus epsilon; pre-damping, not actual damped update size",
                    selector="Endpoint minimum residual or maximum Q; earliest draw wins exact ties; oracle coverage is not deployable accuracy",
                    hypotheses=["Solver margin may affect stopping, preservation, candidate coverage or selected answers",
                                "Replacing task IDs should impair demonstration fit if the reconstructed table supplies useful conditioning"],
                    limitations=["Task-ID table size and shared builder do not certify historical training-input order",
                                 "Task-ID negative control tests functional conditioning, not exact provenance or unseen-task generalization",
                                 "40 identity-view queries; not published augmentation-voted pass@2; no threshold will be chosen by best test accuracy",
                                 "Batch-global halting makes batch composition part of the protocol; small steps or decoded persistence are not proof of fixed points"])
    write_json(a.out / "protocol.json", protocol)
    pilot_q = {(r["task"], r["test_idx"]): r for r in map(json.loads, (PILOT / "queries.jsonl").read_text().splitlines())}
    pilot_d = {(r["task"], r["demo_idx"]): r for r in map(json.loads, (PILOT / "demonstrations.jsonl").read_text().splitlines())}
    started = time.time()
    recs = []
    with torch.inference_mode(), (a.out / "rows.jsonl").open("x") as log:
        for arm, split, rr_all, draws in plans:
            model_utils.FixedPointOptimizer.step = changed_step if arm == "strict_margin000" else original_step
            for b in range(0, len(rr_all), 8):
                rr = rr_all[b:b+8]
                for draw in range(draws):
                    seed = 20260921 + b*100 + draw if split == "queries" else 30260921 + b
                    torch.manual_seed(seed)
                    batch = m.batch(rr)
                    if arm.endswith("deranged_ids"):
                        batch["puzzle_identifiers"] = torch.tensor([deranged[r["task"]] for r in rr], dtype=torch.int32, device="mps")
                    with torch.device("mps"):
                        carry = model.initial_carry(batch)
                    history = {k: [] for k in ("tokens", "exact", "residual", "stepsize", "q")}
                    for _ in range(1000):
                        carry, out = model(carry, batch)
                        pred = out["logits"].argmax(-1).cpu().numpy().astype(np.uint8)
                        history["tokens"].append(pred)
                        history["exact"].append([m.exact(_crop_np(p), r["gt"]) for p, r in zip(pred, rr)])
                        solver = carry.inner_carry.z_L_state
                        history["residual"].append(solver["residues"].cpu().numpy())
                        history["stepsize"].append(solver["stepsize"].flatten().cpu().numpy())
                        history["q"].append(out["q_halt_logits"].cpu().numpy())
                        if bool(carry.halted.all()):
                            break
                    values = {k: np.stack(v, 1) for k, v in history.items()}
                    filename = f"{arm}_{split}_batch{b:03d}_draw{draw}.npz"
                    np.savez_compressed(a.out / filename, **values)
                    for j, r in enumerate(rr):
                        rec = dict(arm=arm, split=split, task=r["task"], example_idx=r["test_idx"], draw=draw, seed=seed,
                                   puzzle_identifier=int(batch["puzzle_identifiers"][j]), artifact=filename, artifact_row=j,
                                   steps=values["exact"].shape[1], exact_by_step=values["exact"][j].tolist(),
                                   final_residual=float(values["residual"][j, -1]), final_stepsize=float(values["stepsize"][j, -1]),
                                   final_q=float(values["q"][j, -1]))
                        if arm == "release_margin001":
                            old_rec = pilot_q[(r["task"], r["test_idx"])]["draws"][draw] if split == "queries" else pilot_d[(r["task"], r["test_idx"])]
                            rec["pilot_correctness_trajectory_matches"] = rec["exact_by_step"] == old_rec["exact_by_step"]
                            rec["pilot_final_residual_abs_diff"] = abs(rec["final_residual"] - old_rec["final_residual"])
                        log.write(json.dumps(rec, allow_nan=False) + "\n")
                        recs.append(rec)
                    log.flush()
                    progress = dict(arm=arm, split=split, completed_examples=b+len(rr), total_examples=len(rr_all),
                                    draw=draw, records=len(recs), wall_seconds=round(time.time()-started, 1))
                    write_json(a.out / "progress.json", progress)
                    print(json.dumps(progress), flush=True)
    summaries = {}
    for arm, split, _, _ in plans:
        selected = [r for r in recs if r["arm"] == arm and r["split"] == split]
        by_key = {}
        for r in selected:
            by_key.setdefault((r["task"], r["example_idx"]), []).append(r)
        summaries[arm+"/"+split] = dict(n=len(by_key), first_draw_correct=sum(v[0]["exact_by_step"][-1] for v in by_key.values()),
            endpoint_coverage=sum(any(r["exact_by_step"][-1] for r in v) for v in by_key.values()),
            all_step_coverage=sum(any(any(r["exact_by_step"]) for r in v) for v in by_key.values()),
            residual_selected=sum(min(v, key=lambda r: r["final_residual"])["exact_by_step"][-1] for v in by_key.values()),
            q_selected=sum(max(v, key=lambda r: r["final_q"])["exact_by_step"][-1] for v in by_key.values()))
    result = dict(status="complete; independent saved-prediction recount and scientific review pending", summaries=summaries,
                  pilot_trajectory_mismatches=sum(not r["pilot_correctness_trajectory_matches"] for r in recs if "pilot_correctness_trajectory_matches" in r),
                  wall_seconds=time.time()-started)
    write_json(a.out / "summary.json", result)
    write_json(a.out / "output_sha256.json", {f.name: sha(f) for f in sorted(a.out.iterdir()) if f.is_file()})
    print("DONE", json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
