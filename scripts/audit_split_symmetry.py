"""Exact Sudoku equivalence search across the training, monitor and test splits.

The repository does not redistribute the Sudoku-Extreme splits. The audit reads their questions
from the prepared dataset built from the public CSVs (docs/REPRODUCTION.md#data; by default
data/sudoku_extreme_seed0_mon512.npz) and checks each array against evidence/split_manifest.json.
With --check it compares the result with evidence/extended_controls/split_symmetry.json.

Adapted from the archived 19 September audit. Invariant signatures only filter
candidate pairs; every surviving pair receives an exact positional search and
digit-bijection check. The audited group is stated explicitly, not all possible
notions of task equivalence. No model or answer labels are used.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
P3=list(itertools.permutations(range(3)))
LINE=np.array([[3*b+r for b,rp in zip(bp,rps) for r in rp]
               for bp in P3 for rps in itertools.product(P3,repeat=3)])


def signature(q):
    m=q!=0; n=len(q)
    def lines(x):
        x=np.sort(x,2)
        key=x[...,0]*100+x[...,1]*10+x[...,2]
        return np.take_along_axis(x,np.argsort(key,1)[...,None],1).reshape(n,9)
    r,c=lines(m.sum(2).reshape(n,3,3)),lines(m.sum(1).reshape(n,3,3))
    swap=(r*(10**np.arange(9))[None]).sum(1)>(c*(10**np.arange(9))[None]).sum(1)
    lo,hi=np.where(swap[:,None],c,r),np.where(swap[:,None],r,c)
    box=np.sort(m.reshape(n,3,3,3,3).sum((2,4)).reshape(n,9),1)
    digits=np.sort(np.stack([(q==k).sum((1,2)) for k in range(1,10)],1),1)
    return np.concatenate([lo,hi,box,digits],1)


def equivalent(a,b):
    if not np.array_equal(signature(a[None]),signature(b[None])):
        return False
    mask=b!=0; row_counts=mask.sum(1)
    for t in (a,a.T):
        rows=t[LINE]
        for ar in rows[((rows!=0).sum(2)==row_counts[None]).all(1)]:
            columns=ar[:,LINE].transpose(1,0,2)
            for ac in columns[((columns!=0)==mask[None]).all((1,2))]:
                forward,inverse={},{}
                for x,y in zip(ac[mask],b[mask]):
                    if forward.setdefault(int(x),int(y))!=y or inverse.setdefault(int(y),int(x))!=x:
                        break
                else:
                    return True
    return False


def audit(path):
    with np.load(path,allow_pickle=False) as z:
        splits={name:z[key].astype(np.int64) for name,key in [('train','train_q'),('monitor','val_q'),('test','test_q')]}
    assert LINE.shape==(1296,9)
    rng=np.random.default_rng(0)
    for a in splits['train'][:20]:
        digits=np.concatenate([[0],rng.permutation(9)+1])
        b=digits[a][LINE[rng.integers(1296)]][:,LINE[rng.integers(1296)]]
        if rng.random()<.5: b=b.T
        assert equivalent(a,b)
        assert np.array_equal(signature(a[None]),signature(b[None]))
    assert not equivalent(splits['train'][0],splits['train'][1])
    signatures={name:signature(q) for name,q in splits.items()}
    indexes={}
    for name,sig in signatures.items():
        index={}
        for i,row in enumerate(sig): index.setdefault(row.tobytes(),[]).append(i)
        indexes[name]=index
    result=dict(group='Digit permutations; row permutations within bands and band permutations; column permutations within stacks and stack permutations; transpose',
                n={name:len(q) for name,q in splits.items()},transformed_positive_checks=20,pairs={})
    for left,right in [('train','test'),('monitor','test'),('train','monitor')]:
        candidates=[(i,j) for i,sig in enumerate(signatures[left]) for j in indexes[right].get(sig.tobytes(),[])]
        matches=[(i,j) for i,j in candidates if equivalent(splits[left][i],splits[right][j])]
        result['pairs'][left+'_vs_'+right]=dict(signature_candidates=len(candidates),equivalent_pairs=len(matches),matches=matches)
        print(f'{left} vs {right}: {len(candidates)} candidates; {len(matches)} equivalent pairs',flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data',type=Path,default=ROOT/'data/sudoku_extreme_seed0_mon512.npz',
                        help='prepared dataset holding train_q, val_q and test_q')
    parser.add_argument('--check',action='store_true',
                        help='compare with evidence/extended_controls/split_symmetry.json')
    parser.add_argument('--out',type=Path,default=ROOT/'outputs/split_symmetry.json')
    args=parser.parse_args()
    if not args.data.exists():
        raise SystemExit(f'{args.data} not found. The repository does not redistribute the Sudoku-Extreme '
                         'splits; build them from the public CSVs as described in docs/REPRODUCTION.md#data.')
    expected=json.loads((ROOT/'evidence/split_manifest.json').read_text())['array_sha256']
    digests={}
    with np.load(args.data,allow_pickle=False) as z:
        for key in ('train_q','val_q','test_q'):
            digests[key]=hashlib.sha256(np.ascontiguousarray(z[key]).tobytes()).hexdigest()
            if digests[key]!=expected[key]:
                raise SystemExit(f'{key} in {args.data} differs from evidence/split_manifest.json')
    result=audit(args.data)
    result['input_array_sha256']=digests
    if args.check:
        recorded=json.loads((ROOT/'evidence/extended_controls/split_symmetry.json').read_text())
        for key in ('group','n','transformed_positive_checks','pairs'):
            assert json.loads(json.dumps(result[key]))==recorded[key],key
        print('PASS: the split audit reproduces evidence/extended_controls/split_symmetry.json')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
