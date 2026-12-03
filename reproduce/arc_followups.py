#!/usr/bin/env python3
"""Independently decode all saved ARC follow-up predictions and recount outcomes.

No neural execution. Ground truth comes from the hashed raw task JSON, rather
than the runner's Boolean flags. Repeated token arrays are decoded once and the
result expanded back to every recorded iteration. The release manifest and exported output manifests must match before results
are emitted. Original execution-source hashes are archived, not revalidated
without the external code and weights; this command performs no inference.
"""
from collections import Counter, defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "evidence/arc/followups"
PUBLIC = ROOT / "evidence/arc"
sys.path.insert(0, str(ROOT / "src"))
from recursive_reasoning.arc_decode import crop_tokens as _crop_np

HASHES = {}
SOURCES = {}
GRID_IDS = {}


def sha(path):
    path = path.resolve()
    if path not in HASHES:
        with path.open("rb") as f:
            HASHES[path] = hashlib.file_digest(f, "sha256").hexdigest()
    return HASHES[path]


def read(path, lines=False):
    SOURCES[str(path.relative_to(ROOT))] = sha(path)
    txt = path.read_text()
    return [json.loads(s) for s in txt.splitlines()] if lines else json.loads(txt)


def paired(a, b):
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    assert a.shape == b.shape
    return dict(n=int(a.size), before=int(a.sum()), after=int(b.sum()),
                gains=int((~a & b).sum()), losses=int((a & ~b).sum()))


def temporal(e):
    e = np.asarray(e, dtype=bool)
    assert e.ndim == 1 and e.size
    first = np.flatnonzero(e)
    return dict(steps=len(e), final=bool(e[-1]), ever=bool(e.any()),
                first=int(first[0]+1) if len(first) else None,
                any_loss=bool((e[:-1] & ~e[1:]).any()), terminal_loss=bool(e.any() and not e[-1]))


def trace_summary(rr):
    tt = [temporal(r["e"]) for r in rr]
    return dict(n=len(rr), final=sum(t["final"] for t in tt), ever=sum(t["ever"] for t in tt),
                any_loss=sum(t["any_loss"] for t in tt), terminal_loss=sum(t["terminal_loss"] for t in tt),
                common_depths=[dict(depth=d, correct=sum(r["e"][d-1] for r in rr), ever=sum(r["e"][:d].any() for r in rr))
                               for d in (1, 4, 8, 16, 32, 64, 128, 256) if all(len(r["e"]) >= d for r in rr)],
                paired_depths={f"{a}_to_{b}": paired([r["e"][a-1] for r in rr], [r["e"][b-1] for r in rr])
                               for a, b in ((16, 32), (32, 64), (16, 64)) if all(len(r["e"]) >= b for r in rr)},
                first_hit_histogram=dict(sorted(Counter(t["first"] for t in tt if t["first"] is not None).items())),
                rollout_length_histogram=dict(sorted(Counter(t["steps"] for t in tt).items())))


def validate_run(name, kind, truth):
    path = EXP / name
    protocol = read(path / "protocol.json")
    manifest = read(path / "output_sha256.json")
    for filename, expected in manifest.items():
        assert sha(path / filename) == expected, ("output mismatch", name, filename)
    assert {p.name for p in path.glob("*.npz")} == {f for f in manifest if f.endswith(".npz")}
    rows = read(path / "rows.jsonl", True)
    original_summary = read(path / "summary.json")
    groups = defaultdict(list)
    for r in rows:
        groups[r["artifact"]].append(r)
    assert set(groups) == {f for f in manifest if f.endswith(".npz")}
    scored = []
    n_frames = 0
    for file_index, (filename, rr) in enumerate(groups.items()):
        with np.load(path / filename, allow_pickle=False) as z:
            tokens = z["tokens"]
            assert tokens.ndim == 3 and tokens.shape[0] == len(rr) and tokens.shape[2] == 900
            used = []
            for r in rr:
                if kind == "fprm":
                    idx = r["artifact_row"]
                    split = "train" if r["split"] == "demonstrations" else "test"
                    qi = r["example_idx"]
                    expected_pid = protocol["deranged_task_ids" if r["arm"].endswith("deranged_ids") else "task_ids"][r["task"]]
                    assert r["puzzle_identifier"] == expected_pid
                else:
                    hits = np.flatnonzero(z["indices"] == r["row_index"])
                    assert len(hits) == 1
                    idx = int(hits[0])
                    split, qi = "test", r["test_idx"]
                    assert protocol["full_row_keys"][r["row_index"]] == [r["task"], qi]
                used.append(idx)
                gt = np.asarray(truth[r["task"]][split][qi]["output"], dtype=np.uint8)
                unique, inverse = np.unique(tokens[idx], axis=0, return_inverse=True)
                flags, ids = [], []
                for pred in unique:
                    grid = _crop_np(pred)
                    flags.append(np.array_equal(grid, gt))
                    key = (grid.shape, grid.tobytes())
                    if key not in GRID_IDS:
                        GRID_IDS[key] = len(GRID_IDS)
                    ids.append(GRID_IDS[key])
                exact = np.asarray(flags, dtype=bool)[inverse]
                grid_ids = np.asarray(ids)[inverse]
                assert exact.tolist() == r["exact_by_step"], (name, filename, idx)
                assert np.array_equal(exact, z["exact"][idx])
                values = {k: z[k][idx].copy() for k in ("residual", "q")}
                if kind == "fprm":
                    values["stepsize"] = z["stepsize"][idx].copy()
                    for k in ("residual", "q", "stepsize"):
                        assert float(values[k][-1]) == r["final_"+k]
                    assert len(exact) == r["steps"]
                else:
                    assert values["residual"].tolist() == r["residual_by_step"]
                    assert values["q"].tolist() == r["q_by_step"]
                    assert len(exact) == 64
                assert all(np.isfinite(v).all() for v in values.values())
                scored.append(dict(**r, e=exact, grid_ids=grid_ids, **values))
                n_frames += len(exact)
            assert sorted(used) == list(range(len(rr)))
        if file_index % 15 == 0:
            print(name, file_index+1, "/", len(groups), "artifacts verified", flush=True)
    keys = [(r["arm"], r.get("split", "queries"), r["task"], r.get("example_idx", r.get("test_idx")), r["draw"]) for r in scored]
    assert len(set(keys)) == len(keys)
    checks = dict(rollouts=len(rows), decoded_outputs=n_frames, prediction_archives=len(groups),
                  execution_source_hashes_recorded=len(protocol["source_sha256"]), output_hashes_checked=len(manifest),
                  decoding_disagreements=0, manifest_disagreements=0)
    return protocol, scored, checks, original_summary


def fprm_results(protocol, rows, summary):
    results = {}
    for plan in protocol["plans"]:
        arm, split = plan["arm"], plan["split"]
        rr = [r for r in rows if r["arm"] == arm and r["split"] == split]
        assert len(rr) == plan["n"] * plan["draws"]
        groups = defaultdict(list)
        for r in rr:
            groups[(r["task"], r["example_idx"])].append(r)
        assert len(groups) == plan["n"]
        for v in groups.values():
            v.sort(key=lambda r: r["draw"])
            assert [r["draw"] for r in v] == list(range(plan["draws"]))
        counts = dict(n=len(groups), first_draw_correct=sum(v[0]["e"][-1] for v in groups.values()),
            endpoint_coverage=sum(any(r["e"][-1] for r in v) for v in groups.values()),
            all_step_coverage=sum(any(r["e"].any() for r in v) for v in groups.values()),
            residual_selected=sum(min(v, key=lambda r: r["residual"][-1])["e"][-1] for v in groups.values()),
            q_selected=sum(max(v, key=lambda r: r["q"][-1])["e"][-1] for v in groups.values()))
        assert counts == summary["summaries"][arm+"/"+split]
        stop_batches = defaultdict(list)
        for r in rr:
            stop_batches[r["artifact"]].append(r)
        stops = Counter()
        for group in stop_batches.values():
            reasons = []
            if max(r["residual"][-1] for r in group) < 0.1:
                reasons.append("residual")
            if max(r["stepsize"][-1] for r in group) < 1e-3:
                reasons.append("stepsize")
            if len(group[0]["e"]) == 1000:
                reasons.append("cap")
            assert reasons
            stops["+".join(reasons)] += 1
        results[arm+"/"+split] = dict(counts=counts,
            per_draw=[trace_summary([r for r in rr if r["draw"] == j]) for j in range(plan["draws"])],
            batch_stop_reasons=dict(stops), total_forward_batch_steps=sum(len(v[0]["e"]) for v in stop_batches.values()),
            endpoint_below_residual_threshold=dict(total=sum(r["residual"][-1] < .1 for r in rr),
                correct=sum(r["residual"][-1] < .1 and r["e"][-1] for r in rr)),
            example_step_sum=sum(len(r["e"]) for r in rr))
    def key(r):
        return r["split"], r["task"], r["example_idx"], r["draw"]
    a = {key(r): r for r in rows if r["arm"] == "release_margin001"}
    b = {key(r): r for r in rows if r["arm"] == "strict_margin000"}
    assert a.keys() == b.keys()
    comparisons = {}
    for split in ("queries", "demonstrations"):
        pairs = [(a[k], b[k]) for k in a if k[0] == split]
        comparisons[split] = dict(final_correctness=paired([r["e"][-1] for r, _ in pairs], [s["e"][-1] for _, s in pairs]),
            ever_correctness=paired([r["e"].any() for r, _ in pairs], [s["e"].any() for _, s in pairs]),
            different_final_grids=sum(r["grid_ids"][-1] != s["grid_ids"][-1] for r, s in pairs),
            different_final_grid_examples=len({(r["task"], r["example_idx"]) for r, s in pairs if r["grid_ids"][-1] != s["grid_ids"][-1]}),
            different_common_prefix_correctness=sum(not np.array_equal(r["e"][:min(len(r["e"]), len(s["e"]))], s["e"][:min(len(r["e"]), len(s["e"]))]) for r, s in pairs),
            different_lengths=sum(len(r["e"]) != len(s["e"]) for r, s in pairs))
    control = {key(r): r for r in rows if r["arm"].endswith("deranged_ids")}
    control_pairs = [(a[k], control[k]) for k in control]
    by_task = defaultdict(list)
    for r, s in control_pairs:
        by_task[r["task"]].append((bool(r["e"][-1]), bool(s["e"][-1])))
    task_fit = {t: all(x for x, _ in v) for t, v in by_task.items()}
    conditioning = dict(paired_demonstrations=paired([r["e"][-1] for r, _ in control_pairs], [s["e"][-1] for _, s in control_pairs]),
        fixed_horizon_demonstrations={str(d): paired([r["e"][d-1] for r, _ in control_pairs], [s["e"][d-1] for _, s in control_pairs]) for d in (16, 32, 64)},
        paired_all_demonstrations_fit=paired([all(x for x, _ in v) for v in by_task.values()], [all(y for _, y in v) for v in by_task.values()]),
        original_query_by_demo_fit={str(flag): dict(n=sum(task_fit[r["task"]] == flag for r in a.values() if r["split"] == "queries" and r["draw"] == 0),
            correct=sum(task_fit[r["task"]] == flag and r["e"][-1] for r in a.values() if r["split"] == "queries" and r["draw"] == 0)) for flag in (True, False)})
    pilot = read(EXP / "fprm_arc1_pilot_20260921_v2/queries.jsonl", True)
    oldq = {(r["task"], r["test_idx"]): r for r in pilot}
    oldd = {(r["task"], r["demo_idx"]): r for r in read(EXP / "fprm_arc1_pilot_20260921_v2/demonstrations.jsonl", True)}
    assert all(r["e"].tolist() == (oldq[(r["task"], r["example_idx"])]["draws"][r["draw"]] if r["split"] == "queries" else oldd[(r["task"], r["example_idx"])])["exact_by_step"] for r in a.values())
    return dict(arms=results, solver_comparison=comparisons, conditioning=conditioning, pilot_trajectories_reproduced=len(a))


def trm_results(protocol, rows, summary):
    fixed = sorted([r for r in rows if r["arm"] == "fixed"], key=lambda r: r["row_index"])
    assert len(fixed) == 419 and [r["row_index"] for r in fixed] == list(range(419))
    e = np.stack([r["e"] for r in fixed])
    cold = {(r["task"], r["test_idx"]): r for r in read(PUBLIC / "cold.jsonl", True)}
    assert all(r["e"][:16].tolist() == cold[(r["task"], r["test_idx"])]["exact_by_step"] for r in fixed)
    assert e.sum(0).tolist() == summary["fixed_correct_by_step"]
    original = read(PUBLIC / "restarts.jsonl", True)
    archived_restart = {(r["task"], r["test_idx"]): r for r in original}
    union = np.array([r["e"].any() or any(d["exact"] for d in archived_restart[(r["task"], r["test_idx"])]["draws"]) for r in fixed])
    fixed_result = dict(**trace_summary(fixed), correct_by_step=e.sum(0).tolist(),
        D16_to_D64=paired(e[:, 15], e[:, 63]), new_discoveries_after_D16=int((~e[:, :16].any(1) & e[:, 16:].any(1)).sum()),
        queries_with_any_correctness_change_after_D16=int((e[:, 16:] != e[:, 15:-1]).any(1).sum()),
        queries_with_any_grid_change_after_D16=sum(bool((r["grid_ids"][16:] != r["grid_ids"][15:-1]).any()) for r in fixed),
        archived_prefix_correctness_comparisons=int(e[:, :16].size), archived_prefix_disagreements=0,
        D64_fixed_plus_archived_D16_restart_endpoint_union=int(union.sum()))
    random = {(r["row_index"], r["draw"]): r for r in rows if r["arm"] == "random"}
    ii = protocol["restart_indices"]
    assert len(ii) == 40 and len(random) == 320
    assert set(random) == {(i, j) for i in ii for j in range(8)}
    keys = [[fixed[i]["task"], fixed[i]["test_idx"]] for i in ii]
    re = np.array([[random[(i, j)]["e"] for j in range(8)] for i in ii])
    residual = np.array([[random[(i, j)]["residual"] for j in range(8)] for i in ii])
    q = np.array([[random[(i, j)]["q"] for j in range(8)] for i in ii])
    budget_rows, selected = [], {}
    for d in (1, 2, 4, 8, 16, 32, 64):
        for k in (1, 2, 4, 8):
            endpoints = re[:, :k, d-1]
            ri = residual[:, :k, d-1].argmin(1)
            qi = q[:, :k, d-1].argmax(1)
            rsel, qsel = endpoints[np.arange(40), ri], endpoints[np.arange(40), qi]
            selected[(d, k)] = rsel
            budget_rows.append(dict(depth=d, starts=k, n=40, first_draw_correct=int(endpoints[:, 0].sum()),
                endpoint_coverage=int(endpoints.any(1).sum()), all_step_coverage=int(re[:, :k, :d].any((1, 2)).sum()),
                residual_selected=int(rsel.sum()), q_selected=int(qsel.sum()),
                fixed_and_random_all_step_union=int((e[ii, :d].any(1) | re[:, :k, :d].any((1, 2))).sum())))
    a, b = re[:, :, :16].any((1, 2)), re.any((1, 2))
    restart_result = dict(n=40, tasks=len({k[0] for k in keys}), query_keys=keys, budget_rows=budget_rows,
        first_hit_histogram=dict(sorted(Counter(int(np.flatnonzero(x.any(0))[0]+1) for x in re if x.any()).items())),
        new_query_discoveries_after_D16=int((~a & b).sum()),
        rollouts_with_any_correctness_change_after_D16=int((re[:, :, 16:] != re[:, :, 15:-1]).any(2).sum()),
        D16_to_D64_first_draw=paired(re[:, 0, 15], re[:, 0, 63]),
        D16_to_D64_endpoint_coverage=paired(re[:, :, 15].any(1), re[:, :, 63].any(1)),
        D16_to_D64_residual_selected=paired(selected[(16, 8)], selected[(64, 8)]),
        D16_k1_to_k8_residual_selected=paired(selected[(16, 1)], selected[(16, 8)]),
        D64_k1_to_k8_residual_selected=paired(selected[(64, 1)], selected[(64, 8)]),
        individual_rollouts=trace_summary(list(random.values())))
    return dict(fixed=fixed_result, sampled_restarts=restart_result)


def verify_release():
    manifest = json.loads((ROOT / "MANIFEST.json").read_text())["files"]
    for filename, record in manifest.items():
        path = (ROOT / filename).resolve()
        assert path.is_relative_to(ROOT), ("path outside release", filename)
        assert sha(path) == record["sha256"], ("release hash mismatch", filename)
    return len(manifest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/arc_followups.json")
    args = ap.parse_args()
    release_count = verify_release()
    truth = read(PUBLIC / "model_data/test_puzzles.json")
    fp, fr, fc, fs = validate_run("fprm_arc1_followup_20260921", "fprm", truth)
    tp, tr, tc, ts = validate_run("trm_arc1_depth64_20260921", "trm", truth)
    assert fp["query_keys"] == [tp["full_row_keys"][i] for i in tp["restart_indices"]]
    result = dict(status="all saved outputs independently rescored; FPRM training-ID provenance still unresolved",
        verification=dict(FPRM=fc, TRM=tc, release_files_checked=release_count), FPRM=fprm_results(fp, fr, fs), TRM=trm_results(tp, tr, ts),
        definitions=dict(exact="native crop, then exact shape and values against raw task JSON", coverage="reference-scored oracle, not returned accuracy",
                         gain_loss="paired query/example identities; positive before-to-after changes and negative changes both counted",
                         time="TRM outer steps and FPRM optimizer iterations are different computation units"),
        source_sha256=SOURCES, recount_source_sha256=sha(Path(__file__)))
    def convert(x):
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))
    normalized = json.loads(json.dumps(result, default=convert))
    reference = read(PUBLIC / "reference/arc_followup_review.json")
    for key in ("FPRM", "TRM", "definitions"):
        assert normalized[key] == reference[key], ("scientific reference mismatch", key)
    result["verification"]["scientific_reference_matches"] = True
    output = args.out
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False, default=convert) + "\n")
    print(json.dumps(dict(output=str(output), verification=result["verification"]), indent=2, default=convert), flush=True)


if __name__ == "__main__":
    main()
