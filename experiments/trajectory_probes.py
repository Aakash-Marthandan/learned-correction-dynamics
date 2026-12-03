"""Record trajectories and explicit state interventions on a released solver."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import jax
import jax.numpy as jnp
from recursive_reasoning import episodic as E, model as M, grid as G, dec_cell as DC, trm_cell as TC
from recursive_reasoning.config import Config
from recursive_reasoning import evaluation as EV


def zero_messages(tree):
    if isinstance(tree,dict):return {k:np.zeros_like(v) if k=='fc' else zero_messages(v) for k,v in tree.items()}
    if isinstance(tree,list):return [zero_messages(v) for v in tree]
    if isinstance(tree,tuple):return tuple(zero_messages(v) for v in tree)
    return tree


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True,help='Prepared dataset or trajectory NPZ containing puz, sol and ids')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=['fixed','random','shared-random','answer','reset-fast','reset-slow','messages-off-after-first','messages-off-first','matched-repair'],default='fixed')
    p.add_argument('--predictions',type=Path,help='For matched-repair: NPZ with ids and pred arrays, joined to the input by ID')
    p.add_argument('--steps',type=int,default=16)
    p.add_argument('--limit',type=int,default=8)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--seed',type=int,default=20260920)
    a=p.parse_args()
    if min(a.steps,a.limit,a.batch)<1:raise ValueError('Steps, limit and batch must be positive')
    saved=E.load_ckpt(a.checkpoint);cfg=Config(**saved['config'])
    if cfg.cell_kind not in ('dec','trm'):raise ValueError('Probe supports digit-field and TRM Sudoku cells')
    st=saved.get('state_ema') or saved['state']
    params=jax.tree.map(jnp.asarray,st['model']);tv=jnp.asarray(st['table'][0])
    cell=DC if cfg.cell_kind=='dec' else TC
    cp=params[cfg.cell_kind]
    z0=cell.z0(cfg,81,rng=None) if cfg.cell_kind=='dec' else cell.z0(cfg,81,rng=None,p=cp)
    z0=jnp.asarray(z0)
    with np.load(a.data,allow_pickle=False) as z:
        puz=z['puz'] if 'puz' in z.files else z['test_q']
        sol=z['sol'] if 'sol' in z.files else z['test_a']
        ids=z['ids'] if 'ids' in z.files else np.arange(len(puz))
        ids,puz,sol=ids[:a.limit],puz[:a.limit],sol[:a.limit]
    if not len(ids) or len(np.unique(ids))!=len(ids):
        raise ValueError('Input must contain nonempty, unique puzzle IDs')
    initial={}
    if a.mode=='matched-repair':
        if a.predictions is None:raise ValueError('--matched-repair requires --predictions')
        with np.load(a.predictions,allow_pickle=False) as z:
            if len(np.unique(z['ids']))!=len(z['ids']):
                raise ValueError('Prediction IDs must be unique')
            lookup={int(i):v for i,v in zip(z['ids'],z['pred'])}
        model=np.stack([lookup[int(i)] for i in ids]).copy()
        model[puz!=0]=puz[puz!=0]
        if not np.isin(model,np.arange(1,10)).all():raise ValueError('Repair grids must contain only digits 1–9')
        random=sol.copy();rng=np.random.default_rng(a.seed)
        for i in range(len(ids)):
            count=int(((model[i]!=sol[i])&(puz[i]==0)).sum())
            positions=rng.choice(np.flatnonzero(puz[i].ravel()==0),count,replace=False)
            flat=random[i].ravel();flat[positions]=(flat[positions]-1+rng.integers(1,9,count))%9+1
        initial={'model_errors':model,'random_errors':random}
    else:initial={a.mode:None}
    a.out.mkdir(parents=True,exist_ok=True)
    off=zero_messages(params) if a.mode.startswith('messages-') else None
    if off is not None and cfg.cell_kind!='dec':raise ValueError('Message intervention requires the digit-field model')
    for condition,answer in initial.items():
        logits=[];preds=[]
        for start in range(0,len(ids),a.batch):
            pp=jnp.asarray(puz[start:start+a.batch],jnp.int32);ss=jnp.asarray(sol[start:start+a.batch],jnp.int32)
            bs=len(pp);carry=jnp.broadcast_to(z0,(bs,)+z0.shape)
            if a.mode in ('random','shared-random'):
                draws=[EV.mi_z0(a.seed,0 if a.mode=='shared-random' else int(i),0,tuple(z0.shape),1.0) for i in ids[start:start+bs]]
                carry=jnp.asarray(np.stack(draws))
            if a.mode=='answer' or answer is not None:
                supplied=ss if answer is None else jnp.asarray(answer[start:start+bs])
                high=jax.vmap(lambda grid:cell.embed_answer(cp,cfg,grid))(supplied)
                carry=carry.at[:,0].set(high)
            void=jax.nn.one_hot(jnp.full((9,9),G.VOID,jnp.int32),M.VOCAB).transpose(2,0,1)
            y=jnp.broadcast_to(void,(bs,)+void.shape);lg_steps=[];pr_steps=[]
            for t in range(a.steps):
                if t>0 and a.mode=='reset-fast':carry=carry.at[:,1].set(z0[1])
                if t>0 and a.mode=='reset-slow':carry=carry.at[:,0].set(z0[0])
                active=off if (a.mode=='messages-off-after-first' and t>0) or (a.mode=='messages-off-first' and t==0) else params
                lg,carry=EV._step(cfg,1.,0.,False)(active,pp,y,tv,carry)
                y=jax.nn.softmax(lg,axis=-1).transpose(0,3,1,2)
                lg_steps.append(np.asarray(lg,np.float32));pr_steps.append(np.asarray(lg.argmax(-1),np.int8))
            logits.append(np.stack(lg_steps));preds.append(np.stack(pr_steps))
        lg=np.concatenate(logits,axis=1);pr=np.concatenate(preds,axis=1)
        metadata=dict(mode=a.mode,condition=condition,steps=a.steps,seed=a.seed,batch=a.batch,
                      checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
                      data_sha256=hashlib.sha256(a.data.read_bytes()).hexdigest(),
                      checkpoint_step=saved['step'],backend=jax.default_backend(),jax_version=jax.__version__,
                      vocabulary='full 11-token vocabulary',normalization=cfg.loss_kind,
                      scope='new finite probe; do not substitute for archived measurements across numerical routes')
        if a.predictions is not None:
            metadata['predictions_sha256']=hashlib.sha256(a.predictions.read_bytes()).hexdigest()
        values=dict(ids=ids,puz=puz,sol=sol,pred=pr,logits=lg,exact=(pr==sol[None]).all(axis=(2,3)),metadata=np.array(json.dumps(metadata)))
        if answer is not None:values['initial_answer']=answer
        np.savez_compressed(a.out/(condition+'.npz'),**values)
        print(json.dumps(dict(condition=condition,n=len(ids),correct_by_step=values['exact'].sum(1).tolist())))


if __name__=='__main__':main()
