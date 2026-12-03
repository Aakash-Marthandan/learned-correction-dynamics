#!/usr/bin/env python3
"""Recount ARC-AGI-1 query coverage in the released TRM (Section 7, Appendix A.4.1).

Run from the repository root: python reproduce/arc_queries.py --check
evidence/arc/queries.jsonl summarizes, per task and query, the demonstration fit, the 64
fixed-start readouts, the original eight Gaussian-start endpoints and, for 40 queries, eight
fresh starts run for 64 iterations. Its sources are listed with their SHA-256 in
evidence/arc/queries_sources.json. This reader first rebuilds the demonstration flags, the
first 16 fixed-start flags and the restart endpoints from those sources, then counts
coverage and returns. Standard library only.
"""
if not __debug__:
    raise SystemExit('Run without -O or -OO: verification requires assertions.')

from pathlib import Path
import argparse
import ast
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'evidence/arc'


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def flags(values):
    return ''.join('1' if value else '0' for value in values)


def parsed(value):
    # Older records store some lists as Python literals inside strings.
    return ast.literal_eval(value) if isinstance(value, str) else value


def check_sources(rows):
    """Tie each summary row to the archived records it was exported from."""
    for name, digest in json.loads((DATA / 'queries_sources.json').read_text()).items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name
    key = lambda r: (r['task'], int(r['test_idx']))
    cold = {key(r): r for r in read_jsonl(DATA / 'cold.jsonl')}
    restarts = {key(r): r for r in read_jsonl(DATA / 'restarts.jsonl')}
    demos = {key(r): r for r in read_jsonl(DATA / 'demonstrations_and_transfer.jsonl')}
    assert len(rows) == len(cold) == len(restarts) == len(demos) == 419
    for row in rows:
        k = (row['task'], row['query'])
        assert row['fixed'][:16] == flags(parsed(cold[k]['exact_by_step'])), k
        assert row['demonstrations'] == flags(parsed(demos[k]['demo_exact'])), k
        draws = parsed(restarts[k]['draws'])
        assert [d['draw'] for d in draws] == list(range(8)), k
        assert row['restart_correct'] == flags(d['exact'] for d in draws), k
        assert row['restart_residual'] == [float(d['resid_final']) for d in draws], k


def pool(correct, residual):
    covered, returned = [], []
    for k in (1, 2, 4, 8):
        covered.append(sum('1' in hits[:k] for hits in correct))
        returned.append(sum(hits[min(range(k), key=scores.__getitem__)] == '1'
                            for hits, scores in zip(correct, residual)))
    return dict(covered=covered, returned=returned)


def recount(rows):
    demos = {}
    for row in rows:
        seen = demos.setdefault(row['task'], row['demonstrations'])
        assert seen == row['demonstrations']
    fitted = [row for row in rows if '0' not in row['demonstrations']]
    traces = [row['fixed'] for row in rows]
    winners = [t for t in traces if '1' in t]
    correct = [row['restart_correct'] for row in rows]
    residual = [row['restart_residual'] for row in rows]
    union = sum('1' in t[:16] or '1' in hits for t, hits in zip(traces, correct))
    fresh = [row['followup'] for row in rows if row['followup']]
    fresh_correct = [''.join(draw['correct'][15] for draw in bank) for bank in fresh]
    fresh_scores = [[draw['residual_at_16'] for draw in bank] for bank in fresh]
    return dict(
        tasks=len(demos),
        queries=len(rows),
        demonstrations=sum(map(len, demos.values())),
        demonstrations_correct=sum(t.count('1') for t in demos.values()),
        all_demos_correct_tasks=sum('0' not in t for t in demos.values()),
        all_demos_correct_queries=len(fitted),
        all_demos_correct_query_successes=sum(row['fixed'][15] == '1' for row in fitted),
        fixed_correct_at_16=sum(t[15] == '1' for t in traces),
        fixed_ever_correct=len(winners),
        last_first_solution=max(t.index('1') + 1 for t in winners),
        fixed_terminal_loss=sum(t[-1] == '0' for t in winners),
        fixed_changing_correctness_after_16=sum(len(set(t[15:])) > 1 for t in traces),
        fixed_wrong_grid_changes_after_16=sum(row['fixed_grid_changed_after_16']
                                               and row['fixed'][15] == '0' for row in rows),
        original_endpoint_pool=pool(correct, residual),
        all_correct=sum('0' not in t for t in correct),
        all_wrong=sum('1' not in t for t in correct),
        mixed=sum('1' in t and '0' in t for t in correct),
        union_covered=union,
        union_uncovered=len(rows) - union,
        followup_queries=len(fresh),
        followup_endpoint_pool_at_16=pool(fresh_correct, fresh_scores),
        followup_covered_through_64=sum(any('1' in draw['correct'] for draw in bank)
                                        for bank in fresh),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check', action='store_true', help='compare with evidence/arc/queries_reference.json')
    ap.add_argument('--output', type=Path, default=ROOT / 'outputs/arc_queries.json')
    args = ap.parse_args()
    rows = read_jsonl(DATA / 'queries.jsonl')
    check_sources(rows)
    result = recount(rows)
    if args.check:
        expected = json.loads((DATA / 'queries_reference.json').read_text())
        assert result == expected, 'Recount disagrees with the reference results'
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(f"{result['queries']} queries: fixed start {result['fixed_correct_at_16']} at 16; eight starts "
          f"{result['all_correct']} all correct, {result['mixed']} mixed, {result['all_wrong']} all wrong; "
          f"union with the fixed trajectory covers {result['union_covered']}, misses {result['union_uncovered']}")
    print('PASS: ARC query coverage recounted; summary rows agree with the archived records')


if __name__ == '__main__':
    main()
