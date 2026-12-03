"""Recount structured corruption and message replay from the included observations.

NumPy only; no model execution. Saved implementation-validation reports are
checked as records, not represented as newly executed continuation tests.
"""
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np
from repair_state_controls import paired_interval

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'evidence/structured_replay_controls'


def conflicts(g,p,s):
    wrong=(g!=s)&(p==0);duplicate=np.zeros_like(g,dtype=bool);clue=np.zeros_like(duplicate)
    for r in range(9):
        for c in range(9):
            peer=np.zeros((9,9),bool);peer[r,:]=True;peer[:,c]=True
            peer[r//3*3:r//3*3+3,c//3*3:c//3*3+3]=True;peer[r,c]=False
            duplicate[:,r,c]=(g[:,peer]==g[:,r,c,None]).any(1)
            clue[:,r,c]=(p[:,peer]==g[:,r,c,None]).any(1)
    return dict(wrong=int(wrong.sum()),clue_conflicts=int((wrong&clue).sum()),
                conflict_free_fraction=float((wrong&~duplicate).sum()/wrong.sum()))


def compare(actual,expected,path=''):
    if isinstance(expected,dict):
        assert set(actual)==set(expected),path
        for key in expected:compare(actual[key],expected[key],path+'/'+key)
    elif isinstance(expected,list) and expected and isinstance(expected[0],dict):
        assert len(actual)==len(expected),path
        for j,(a,b) in enumerate(zip(actual,expected)):compare(a,b,path+f'/{j}')
    elif isinstance(expected,(list,int,float,bool)):
        assert np.allclose(actual,expected,atol=1e-11,rtol=1e-11),(path,actual,expected)
    else:assert actual==expected,(path,actual,expected)


def main():
    reference=json.loads((DATA/'reference.json').read_text())
    provenance=json.loads((DATA/'provenance.json').read_text())
    with zipfile.ZipFile(DATA/'observations.npz') as archive:
        assert set(archive.namelist())=={k+'.npy' for k in provenance['exported_arrays']}
        for key,record in provenance['exported_arrays'].items():
            raw=archive.read(key+'.npy');assert hashlib.sha256(raw).hexdigest()==record['npy_sha256']
            a=np.load(io.BytesIO(raw),allow_pickle=False)
            assert list(a.shape)==record['shape'] and str(a.dtype)==record['dtype']
    result=dict(repair={},messages={},input_statistics={})
    with np.load(DATA/'observations.npz',allow_pickle=False) as z:
        puz,sol=z['input__puz'],z['input__sol'];empty=puz==0;eligible=z['input__wrong_count']>0
        assert len(sol)==512 and eligible.sum()==438
        for name in ['eqr','uniform_0','legal_random_0']+[f'consistent_random_{j}' for j in range(4)]:
            grid=z['input__'+name]
            assert np.array_equal(grid[~empty],puz[~empty])
            assert np.array_equal(((grid!=sol)&empty).sum((1,2)),z['input__wrong_count'])
            result['input_statistics'][name]=conflicts(grid,puz,sol)
            if name.startswith('consistent'):assert result['input_statistics'][name]['clue_conflicts']==0
        def measures(pred):
            e=((pred[0]!=sol)&empty).sum((1,2))/empty.sum((1,2))
            return float(100*e[eligible].mean()),(pred[-1]==sol).all((1,2))[eligible]
        for w in (128,192,256):
            eqr,eqend=measures(z[f'repair_{w}__eqr'])
            ds=[measures(z[f'repair_{w}__structured_{j}']) for j in range(4)]
            early=[x[0] for x in ds];ends=np.stack([x[1] for x in ds])
            result['repair'][f'Attention {w}']=dict(eqr=eqr,early_draws=early,structured=float(np.mean(early)),
                eqr_endpoint=int(eqend.sum()),endpoint_draws=ends.sum(1).tolist(),
                endpoint_delta_pp=float(100*(ends.mean(0)-eqend).mean()),
                ci=paired_interval(ends.mean(0),eqend,z['input__rating_bin'][eligible]))
            intact=z[f'messages_{w}__intact'];target=z[f'messages_{w}__sol'];ids=z[f'messages_{w}__ids']
            c=(intact==target).all((2,3));first=c[0]
            row=dict(initial_correct=int(first.sum()),intact_final=int(c[-1].sum()),intact_new=int((~first&c[-1]).sum()))
            for mode in ('messages_frozen','messages_mean'):
                pred=z[f'messages_{w}__{mode}'];assert np.array_equal(pred[0],intact[0])
                exact=(pred==target).all((2,3));last=exact[-1]
                discoveries=[dict(id=int(ids[i]),initial_wrong=int((pred[0,i]!=target[i]).sum()),
                                  first_correct=int(np.flatnonzero(exact[:,i])[0]+1)) for i in np.flatnonzero(~first&last)]
                row[mode]=dict(final=int(last.sum()),new_final=int((~first&last).sum()),new_ever=int((exact.any(0)&~first).sum()),
                    initial_retained_every_iteration=int((exact.all(0)&first).sum()),initially_correct_lost_at_end=int((first&~last).sum()),
                    discoveries=discoveries,grids_unchanged_last=int((pred[-1]==pred[-2]).all((1,2)).sum()))
            validation=reference['messages'][str(w)]['implementation_validation']
            assert validation['passed'] and validation['n_first_states']==256 and validation['intact_n']==64
            assert validation['intact_iterations']==16
            for block in validation['checks']:
                for condition in ('first_state','replay_first_state'):
                    assert all(v['bitwise'] and v['max_abs']==0 for v in block[condition].values())
            row['implementation_validation']=validation
            result['messages'][str(w)]=row
        for code,label in [('C5','MLP 192'),('EQR','EqR')]:
            e=[float(z[f'port_{code}__structured_{j}_e1'][eligible].mean()*100) for j in range(4)]
            ends=[int(z[f'port_{code}__structured_{j}_ex16'][eligible].sum()) for j in range(4)]
            eq=int(z[f'port_{code}__eqr_ex16'][eligible].sum())
            result['repair'][label]=dict(eqr=float(z[f'port_{code}__eqr_e1'][eligible].mean()*100),early_draws=e,
                structured=float(np.mean(e)),eqr_endpoint=eq,endpoint_draws=ends,endpoint_delta_pp=float(100*(np.mean(ends)-eq)/438))
    compare(result,reference)
    path=ROOT/'outputs/structured_replay_controls.json';path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result,indent=2)+'\n')
    print('Structured-error counts, conflicts, paired intervals, replay preservation/discovery and saved validation records match.')

if __name__=='__main__':main()
