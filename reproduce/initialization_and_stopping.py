"""Recount initialization robustness, state swaps, stopping and return accounting.

Uses retained observations only; no neural inference, network or private files.
"""
if not __debug__:
 raise SystemExit('Run without Python -O/-OO; checks require assertions.')

from pathlib import Path
import argparse,csv,json,math
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'evidence/initialization_and_stopping'
def load(path):return np.load(path,allow_pickle=False)
def same(actual,expected,label):
 if isinstance(expected,dict):
  for k,v in expected.items():same(actual[k],v,label+'.'+k)
 elif isinstance(expected,list):
  assert len(actual)==len(expected),label
  for i,(a,e) in enumerate(zip(actual,expected)):same(a,e,label+'.'+str(i))
 elif isinstance(expected,(int,float)) and not isinstance(expected,bool):
  assert math.isclose(float(actual),float(expected),rel_tol=1e-10,abs_tol=1e-12),(label,actual,expected)
 else:assert actual==expected,(label,actual,expected)
def recount():
 ref=json.loads((DATA/'reference_results.json').read_text())
 meta=json.loads((DATA/'metadata.json').read_text())
 result={};series={};flags={}
 for p in sorted((ROOT/'evidence/initialization').glob('s*.npz')):
  step=int(p.stem[1:]);series[step]={};flags[step]={}
  with load(p) as d:
   for s in ['cold','ri','rifix','sym','anchor']:
    if s+'_ex' not in d:continue
    x=d[s+'_ex'].astype(bool);flags[step][s]=x
    series[step][s]={'endpoint':int(x[-1].sum()),'ever':int(x.any(0).sum()),'terminal_losses':int((x.any(0)&~x[-1]).sum())}
 assert len(series)==38
 steps=sorted(s for s in series if s>50000);assert len(steps)==25
 post={'steps':steps,'n_checkpoints':len(steps)}
 for s in ['cold','ri','rifix']:
  ends=[series[t][s]['endpoint'] for t in steps]
  post[s]={'median':float(np.median(ends)),'q1':float(np.percentile(ends,25)),'q3':float(np.percentile(ends,75)),
   'min':min(ends),'max':max(ends),'ever_median':float(np.median([series[t][s]['ever'] for t in steps])),
   'terminal_losses_total':sum(series[t][s]['terminal_losses'] for t in steps)}
 gaps=np.array([series[t]['ri']['endpoint']-series[t]['cold']['endpoint'] for t in steps])
 post['gap_ri_minus_cold']={'at_least_50':int((gaps>=50).sum()),'at_least_20':int((gaps>=20).sum()),'under_5':int((gaps<5).sum()),'median':float(np.median(gaps))}
 post['rank_of_94k_fixed_start_ascending']=1+sum(series[t]['cold']['endpoint']<series[94000]['cold']['endpoint'] for t in steps)
 post['is_minimum']=post['rank_of_94k_fixed_start_ascending']==1
 same(post,ref['initialization']['post50k'],'post50k')
 init={'post50k':post,'within_budget_22k':series[22000],'draws':{},'temporary_losses':{}}
 same(init['within_budget_22k'],ref['initialization']['within_budget_22k'],'within_budget_22k')
 for s in ['ri','rifix']:
  init['temporary_losses'][s]={str(t):int((flags[t][s][:-1]&~flags[t][s][1:]).any(0).sum()) for t in steps if (flags[t][s][:-1]&~flags[t][s][1:]).any()}
 assert init['temporary_losses']=={'ri':{},'rifix':{'90000':1}}
 assert flags[90000]['rifix'][2:,90].all()
 for step in meta['steps']:
  values={}
  with load(DATA/f'starts_{step}.npz') as d:
   for s,old in [('cold','cold'),('ri_orig','ri'),('rifix_orig','rifix')]:assert np.array_equal(d[s+'_ex'],flags[step][old])
   for name in meta['draws'][str(step)]:
    x=d[name+'_ex'].astype(bool);assert not (x[:-1]&~x[1:]).any()
    values[name]={'endpoint':int(x[-1].sum()),'ever':int(x.any(0).sum()),
      'preserved_fixed':int((flags[step]['cold'][-1]&x[-1]).sum()),'losses_after_success':int((x.any(0)&~x[-1]).sum())}
  same(values,ref['initialization']['draws'][str(step)],'draws.'+str(step));init['draws'][str(step)]=values
 result['initialization']=init;result['swaps']={}
 for step in meta['swap_steps']:
  with load(DATA/f'swaps_{step}.npz') as d:
   F,G=d['exF'],d['exG'];assert np.array_equal(F,flags[step]['cold']) and np.array_equal(G,flags[step]['ri'])
   primary={};controls={}
   for i in range(128):
    for t in range(1,16):
     if F[t-1,i] and G[t-1,i]:
      if i not in primary and not F[t,i] and G[t,i]:primary[i]=t
      if i not in controls and F[t,i] and G[t,i]:controls[i]=t
   stable={i:t for i,t in controls.items() if i not in primary};n=len(primary)
   same({'cases':n,'stable_controls':len(stable)},ref['swap_counts'][str(step)],'swap_counts.'+str(step))
   assert all(d['ex_F_from_sham'][t,i]==F[t,i] for i,t in {**controls,**primary}.items())
   counts={};fractions={k:{} for k in ['rescue','transfer','endpoint_rescue','endpoint_transfer']}
   for component in ['perp','h','l','z']:
    f,g=d['ex_F_from_'+component+'G'],d['ex_G_from_'+component+'F']
    v=[sum(bool(f[t,i]) for i,t in primary.items()),sum(not bool(g[t,i]) for i,t in primary.items()),
       sum(bool(f[-1,i]) for i in primary),sum(not bool(g[-1,i]) for i in primary)]
    for k,c in zip(fractions,v):fractions[k][component]=c/n
    assert all(f[t,i] and g[t,i] for i,t in stable.items())
    counts[component]=dict(zip(fractions,v))
   same(fractions,ref['swaps'][str(step)],'swaps.'+str(step))
   assert max(meta['swap_numeric_gates'][str(step)]['score_shift_max'].values())<9.1e-7
   result['swaps'][str(step)]={'cases':n,'stable_controls':len(stable),'counts':counts,'earliest_loss_index':primary}
 result['stopping']={};account={'fixed_start':{},'mlp':{},'banks':{},'arc':{}}
 for w in [128,192,256]:
  with load(ROOT/f'evidence/benchmark/attention_{w}_d64.npz') as d,load(DATA/f'first_valid_{w}.npz') as v:
   x=np.unpackbits(d['exact_by_step'].astype(np.uint8),axis=1,bitorder='little')[:,:64].astype(bool)
   n=len(x);assert n==422786;has=x.any(1);fe=np.where(has,x.argmax(1),-1)
   assert np.array_equal(v['first_valid'],fe) and np.array_equal(has,x[:,-1])
   assert np.array_equal(d['cold_exact'],x[:,-1])
   charged=np.where(fe>=0,fe+1,64);a=int(has.sum());loss=int((x[:,:-1]&~x[:,1:]).any(1).sum())
   row={'fixed_d64_exact':a,'stopping_exact':a,'never_valid':n-a,
     'charged_iterations':{'mean':float(charged.mean()),'median':float(np.median(charged)),
       'p90':float(np.percentile(charged,90)),'p99':float(np.percentile(charged,99)),
       'max':int(charged.max()),'share_le_2':float((charged<=2).mean()),
       'share_le_4':float((charged<=4).mean()),'share_le_16':float((charged<=16).mean())},
     'charged_iterations_hist_1_to_64':np.bincount(charged,minlength=65)[1:].tolist()}
   same(row,ref['stopping'][str(w)],'stopping.'+str(w));result['stopping'][str(w)]=row
   account['fixed_start'][f'attention_{w}_fulltest_d64']={'n':n,'U':a,'C':a,'A':a,'any_loss':loss}
 for key,expected in ref['accounting']['mlp'].items():
  rest=key.removeprefix('mlp192_');step,start=rest.split('_',1);x=flags[int(step)][start]
  account['mlp'][key]={'n':x.shape[1],'U':int(x.any(0).sum()),'C':int(x[-1].sum()),'A':int(x[-1].sum())}
 for name,expected in ref['accounting']['banks'].items():
  with load(ROOT/'evidence/selection'/f'{name}.npz') as d:
   x=d['mi_exact_k'].astype(bool);scores=d['mi_resid_k'];cold=d['cold_exact'].astype(bool);n,kmax=x.shape
   row={'n':n,'K':kmax,'fixed_start_endpoint':int(cold.sum()),'curve':{}}
   for ks in expected['curve']:
    k=int(ks);e=x[:,:k];c=int(e.any(1).sum());a=int(e[np.arange(n),scores[:,:k].argmin(1)].sum())
    row['curve'][ks]={'C':c,'A':a,'missed':c-a,'uncovered':n-c,'verifier':int((cold|e.any(1)).sum())}
   account['banks'][name]=row
 for group in ['fixed_start','mlp','banks']:same(account[group],ref['accounting'][group],'accounting.'+group)
 cold=[json.loads(l) for l in (ROOT/'evidence/arc/cold.jsonl').read_text().splitlines()]
 restarts=[json.loads(l) for l in (ROOT/'evidence/arc/restarts.jsonl').read_text().splitlines()]
 key=lambda r:(r['task'],r['test_idx'],r['aug_id'])
 by={key(r):r for r in restarts}
 x=np.array([r['exact_by_step'] for r in cold],bool);n=len(x)
 u,a=int(x.any(1).sum()),int(x[:,-1].sum())
 account['arc']['arc_fixed_d16']={'n':n,'U':u,'C':a,'A':a,'terminal_losses':u-a}
 e=np.array([[v['exact'] for v in by[key(r)]['draws']] for r in cold],bool)
 scores=np.array([[v['resid_final'] for v in by[key(r)]['draws']] for r in cold])
 row={'n':n,'U':'unmeasured (endpoints)','curve':{},'fixed_endpoint_exact':a,'union_with_fixed_trajectory_readouts':int((x.any(1)|e.any(1)).sum())}
 for k in [1,2,4,8]:
  c=int(e[:,:k].any(1).sum());a=int(e[np.arange(n),scores[:,:k].argmin(1)].sum())
  row['curve'][str(k)]={'C':c,'A':a,'missed':c-a,'uncovered':n-c}
 account['arc']['arc_bank_d16']=row
 for name,expected in ref['accounting']['arc'].items():same(account['arc'][name],{k:v for k,v in expected.items() if k!='label'},'accounting.arc.'+name)
 result['accounting']=account;result['timing']={}
 for w in [128,192]:
  with (DATA/f'timing_{w}.csv').open() as f:rows=list(csv.DictReader(f))
  assert len(rows)==128
  fixed=np.array([float(r['t_D64']) for r in rows]);stop=np.array([float(r['t_stop']) for r in rows])
  assert all(r['stop_exact']==r['fixed_d64_exact'] and r['first_valid']==r['first_valid_stop_pass'] for r in rows)
  assert all(int(r['iterations_charged'])==(int(r['first_valid'])+1 if int(r['first_valid'])>=0 else 64) for r in rows)
  v={'correct':sum(r['stop_exact']=='True' for r in rows),'mean_iterations':float(np.mean([int(r['iterations_charged']) for r in rows])),
    'mean_fixed_seconds':float(fixed.mean()),'mean_stop_seconds':float(stop.mean()),'mean_latency_ratio':float(fixed.mean()/stop.mean())}
  same(v,ref['timing'][str(w)],'timing.'+str(w));result['timing'][str(w)]=v
 return result
if __name__=='__main__':
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true')
 parser.add_argument('--output',type=Path,default=ROOT/'outputs/initialization_and_stopping.json');args=parser.parse_args()
 result=recount()
 out=args.output;out.parent.mkdir(parents=True,exist_ok=True)
 out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
 print('PASS: initialization, all swap directions, full-test stopping, latency and failure accounting')

