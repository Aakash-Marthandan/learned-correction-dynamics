"""Guard the scientific distinctions checked by the extended-controls recount."""
import json
import numpy as np
import pytest
from extended_controls import conflict_counts, matched_corruption, timestamp_rate, aligned
from audit_split_symmetry import equivalent, signature, LINE


def solved_grid():
    row,col=np.indices((9,9))
    return ((row*3+row//3+col)%9+1).astype(np.int64)


def test_given_conflict_refutes_wrong_digit_but_peer_conflict_can_touch_correct_cell():
    solution=solved_grid()[None]
    puzzle=np.zeros_like(solution); puzzle[0,0,1]=solution[0,0,1]
    grid=solution.copy(); grid[0,0,0]=solution[0,0,1]
    result=conflict_counts(grid,puzzle,solution)
    assert result['wrong']['n']==1 and result['wrong']['given_conflict']==1
    assert result['correct']['given_conflict']==0
    assert result['correct']['any_conflict']>0


def test_corruption_is_exact_count_and_preserves_clues_and_puzzle_identity():
    sol=np.repeat(solved_grid()[None],2,axis=0)
    empty=np.ones_like(sol,dtype=bool); empty[:,0,:]=False
    ids=np.array([700,12]); counts=np.array([0,17])
    out=matched_corruption(sol,empty,counts,ids)
    assert ((out!=sol)&empty).sum((1,2)).tolist()==[0,17]
    assert np.array_equal(out[~empty],sol[~empty])
    rev=matched_corruption(sol[::-1],empty[::-1],counts[::-1],ids[::-1])
    assert np.array_equal(out,rev[::-1])


def test_rounded_equal_timestamps_keep_optimizer_steps(tmp_path):
    rows=[dict(step=s,time=t) for s,t in [(2050,'2026-09-22T00:00:00'),
           (2100,'2026-09-22T00:00:00'),(2150,'2026-09-22T00:00:01')]]
    path=tmp_path/'times.json';path.write_text(json.dumps(rows))
    r=timestamp_rate(path,2000,10000)
    assert r['optimizer_steps']==100 and r['seconds']==1 and r['steps_per_second']==100


def test_pairing_reorders_ids_and_rejects_missing_cases(tmp_path):
    path=tmp_path/'records.npz'
    np.savez(path,idx=np.array([8,1,5]),cold_exact=np.array([True,False,True]))
    assert aligned(path,np.array([1,8,5])).tolist()==[False,True,True]
    with pytest.raises(AssertionError): aligned(path,np.array([2]))


def test_symmetry_search_finds_transformed_puzzle_and_rejects_digit_inconsistency():
    a=solved_grid(); a[::2,::2]=0
    digits=np.array([0,4,2,7,1,5,9,3,8,6])
    b=digits[a][LINE[123]][:,LINE[876]].T
    assert equivalent(a,b)
    assert np.array_equal(signature(a[None]),signature(b[None]))
    # A full valid grid cannot be equivalent to one with a duplicate in a row.
    bad=solved_grid();bad[0,0]=bad[0,1]
    assert not equivalent(solved_grid(),bad)
