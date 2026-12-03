#!/usr/bin/env python3
"""Recount the ARC boundary claims from saved rows, without neural execution."""
from pathlib import Path
import argparse
import hashlib
import numpy as np
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from recursive_reasoning.arc_decode import crop_tokens
from arc_followups import verify_release
import json

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "evidence/arc"
sources = {}


def read(path, lines=False):
    data = path.read_bytes()
    sources[str(path.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
    return [json.loads(s) for s in data.splitlines()] if lines else json.loads(data)


def keyed(name):
    rows = read(PUBLIC / name, True)
    out = {(r["task"], r["test_idx"]): r for r in rows}
    assert len(rows) == len(out)
    return out


def readout_control():
    path = PUBLIC / "followups/trm_arc_readout_retention_20260921"
    protocol = read(path / "protocol.json")
    rows = read(path / "rows.jsonl", True)
    summary = read(path / "summary.json")
    truth = read(PUBLIC / "model_data/test_puzzles.json")
    cold = keyed("cold.jsonl")
    source = path / "predictions.npz"
    sources[str(source.relative_to(ROOT))] = hashlib.sha256(source.read_bytes()).hexdigest()
    n = len(rows)
    assert n == 40 and len({(r["task"], r["test_idx"]) for r in rows}) == n
    frames = 0
    with np.load(source, allow_pickle=False) as z:
        assert z["indices"].tolist() == protocol["query_indices"]
        assert [[r["task"], r["test_idx"]] for r in rows] == protocol["row_keys"]
        for i, row in enumerate(rows):
            gt = np.asarray(truth[row["task"]]["test"][row["test_idx"]]["output"])
            for branch in ("natural", *protocol["branches"]):
                flags = [np.array_equal(crop_tokens(p), gt) for p in z[branch][i]]
                expected = row["natural_exact"] if branch == "natural" else row["exact_by_branch"][branch]
                assert flags == expected
                frames += len(flags)
            assert np.array_equal(crop_tokens(z["injected_tokens"][i]), gt) == row["injected_exact"]
            assert row["injected_exact"] and row["baseline_exact"] == row["natural_exact"][-1]
            assert row["natural_exact"] == cold[(row["task"], row["test_idx"])]["exact_by_step"]
            frames += 1
    result = dict(n=n, baseline_correct=sum(r["baseline_exact"] for r in rows),
        archive_all_steps_exact_match=n, branches={})
    for branch in protocol["branches"]:
        result["branches"][branch] = dict(
            correct_by_step=[sum(r["exact_by_branch"][branch][t] for r in rows) for t in range(8)],
            all_steps_correct=sum(all(r["exact_by_branch"][branch]) for r in rows),
            all_steps_correct_given_baseline_wrong=sum(all(r["exact_by_branch"][branch]) and not r["baseline_exact"] for r in rows),
            terminal_correct_given_baseline_wrong=sum(r["exact_by_branch"][branch][-1] and not r["baseline_exact"] for r in rows))
    assert result == {k:v for k,v in summary.items() if k != "wall_seconds"}
    result["decoded_outputs_checked"] = frames
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "outputs/arc_boundary.json")
    args = ap.parse_args()
    release_files = verify_release()
    cold = keyed("cold.jsonl")
    starts = keyed("restarts.jsonl")
    transfer = keyed("demonstrations_and_transfer.jsonl")
    assert cold.keys() == starts.keys() == transfer.keys()
    assert len(cold) == 419
    demo_by_task = {}
    for r in transfer.values():
        if r["task"] in demo_by_task:
            assert demo_by_task[r["task"]] == r["demo_exact"]
        demo_by_task[r["task"]] = r["demo_exact"]
    time_set = {k for k, r in cold.items() if any(r["exact_by_step"])}
    restart_set = {k for k, r in starts.items() if any(d["exact"] for d in r["draws"])}
    public = dict(n_queries=len(cold), n_tasks=len(demo_by_task),
                  correct_by_step=[sum(r["exact_by_step"][t] for r in cold.values()) for t in range(16)],
                  first_to_last_gains=sum(not r["exact_by_step"][0] and r["exact_by_step"][-1] for r in cold.values()),
                  first_to_last_losses=sum(r["exact_by_step"][0] and not r["exact_by_step"][-1] for r in cold.values()),
                  ever_correct=len(time_set),
                  any_correct_to_wrong_transition=sum(any(a and not b for a, b in zip(r["exact_by_step"], r["exact_by_step"][1:])) for r in cold.values()),
                  ever_correct_terminal_wrong=sum(k in time_set and not r["exact_by_step"][-1] for k, r in cold.items()),
                  restart_coverage=len(restart_set),
                  restart_residual_selected=sum(min(r["draws"], key=lambda d: d["resid_final"])["exact"] for r in starts.values()),
                  time_and_start_intersection=len(time_set & restart_set), time_only=len(time_set - restart_set), start_only=len(restart_set - time_set),
                  time_start_union=len(time_set | restart_set), missing_from_time_start_union=len(cold.keys() - (time_set | restart_set)),
                  demonstration_pairs=sum(map(len, demo_by_task.values())), demonstrations_correct=sum(sum(v) for v in demo_by_task.values()),
                  tasks_all_demonstrations_correct=sum(all(v) for v in demo_by_task.values()),
                  query_groups={str(flag): dict(n=sum(r["all_demos_exact"] == flag for r in transfer.values()),
                                               correct=sum(r["cold_exact"] and r["all_demos_exact"] == flag for r in transfer.values())) for flag in [True, False]},
                  transfer_gains=sum(r["carried_exact"] and not r["cold_exact"] for r in transfer.values()),
                  transfer_losses=sum(r["cold_exact"] and not r["carried_exact"] for r in transfer.values()))
    native = {}
    valhard = read(PUBLIC / "supporting/valhard.json")["valhard"]
    for name, run in [("C53", "pretrain13_C53"), ("Dri", "pretrain13_Dri")]:
        cfg = read(PUBLIC / "supporting" / name / "config.json")
        rr = read(PUBLIC / "supporting" / name / "results.jsonl", True)
        assert set(r["task"] for r in rr) == set(valhard)
        assert not set(valhard) & set(cfg["corpus_task_ids"])
        assert cfg["config"].get("cell_kind", "rg") == "rg"
        queries = [q for r in rr for q in r["queries"]]
        assert all(len(q["draws"]) == 32 for q in queries)
        table = [[sum(q["retain"]["gt"] == retained and any(d["exact"] for d in q["draws"]) == hit for q in queries)
                  for hit in [True, False]] for retained in [True, False]]
        native[name] = dict(n_tasks=len(rr), n_queries=len(queries), cell_kind="rg", not_DEC_ARC=True,
                            pretraining_overlap_with_valhard=0, query_counts_by_retention_then_coverage=table,
                            table_rows=["retained", "not_retained"], table_columns=["restart_hit", "restart_miss"],
                            clean_D16=sum(q["dyn"]["limit_exact"] for q in queries),
                            residual_selected=sum(min(q["draws"], key=lambda d: d["res_y"])["exact"] for q in queries),
                            retention_protocol="one-hot correct answer canvas; reset companion; 8 final-map-only updates; all decoded outputs exact",
                            coverage_protocol="32 uniform random full color canvases; D16 trained time ramp; endpoint exactness",
                            inference="observed association, not equivalence or a fixed-point existence test")
    out = dict(public_TRM=public, supporting_ConceptARC=native, source_sha256=sources,
               scope="Public TRM primary; earlier non-DEC-ARC ConceptARC secondary; distinct checkpoints, encodings and schedules are not pooled.")
    reference = read(PUBLIC / "reference/arc_boundary.json")
    assert public == reference["public_TRM"] and native == reference["supporting_ConceptARC"]
    out["exploratory_readout_control"] = readout_control()
    out["verification"] = dict(release_files_checked=release_files, scientific_reference_matches=True)
    dst = args.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"output":str(dst), "verification":out["verification"], "readout_decoded_outputs":out["exploratory_readout_control"]["decoded_outputs_checked"]}, indent=2))


if __name__ == "__main__":
    main()
