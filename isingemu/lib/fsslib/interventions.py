"""Intervention pilot on actual learned kernels: collect -> lock perturbations -> rollout.

Every subcommand defaults to a side-effect-free plan. Simulation/tuning requires
--execute --device explicitly. No training pipeline is invoked.
The pilot is source NN only; it is not a certified safe-size predictor.

Design:
- collect: default burn-in 3000 sweeps (= legacy_core jobs.job_train at L16); lower only for tests.
- tune: one-sided grids with a fixed sign per run (thermal 0..+-.6 in fine-T units,
  spatial 0..+-3, persistence 0...6), bracketed refinement to |dNLL-target|<=tol/4,
  several targets per run (one lock_dnll<target>.json each), paired dNLL with a
  temperature-stratified chain-level SE; heldout MATCHED iff |dNLL-target|<=max(tol,2SE).
- rollout: accepts several locks; variants are named <direction>_d<target>.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
from .metrics import mode_statistics, rank_rhat, acf_error

import isingemu

SIM_PY=isingemu.path('lib/legacy_core/sim.py')
MODES=[(0, 0), (1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2)]


def stream_seed(*labels):
    return int.from_bytes(hashlib.sha256(repr(labels).encode()).digest()[:8], 'little') % (2**62)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def clean(obj):
    if isinstance(obj, Path): return str(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, np.integer): return int(obj)
    if isinstance(obj, np.ndarray): return clean(obj.tolist())
    if isinstance(obj, dict): return {str(k):clean(v) for k,v in obj.items()}
    if isinstance(obj, (list, tuple)): return [clean(v) for v in obj]
    return obj


def save(path, obj):
    with Path(path).open('x') as f:
        f.write(json.dumps(clean(obj), indent=2, allow_nan=False)+'\n')


def new_output(path):
    path=Path(path).resolve()
    path.mkdir(parents=True, exist_ok=False)
    return path


def probabilities(net, x, T, direction, strength):
    import torch
    if not math.isfinite(strength) or direction not in ('baseline','thermal','spatial','persistence'):
        raise ValueError('Unknown direction or nonfinite strength')
    if direction=='thermal' and bool((T+strength <= 0).any()):
        raise ValueError('Temperature must stay positive')
    logits=net(x, T+strength if direction=='thermal' else T)
    if direction=='spatial':
        nb=sum(torch.roll(x, s, d) for s,d in ((1,1),(-1,1),(1,2),(-1,2)))/4
        q=torch.arange(-2,3,device=x.device,dtype=x.dtype).view(1,5,1,1)/2
        logits=logits+strength*q*nb[:,None]
    p=logits.softmax(1)
    if direction=='persistence':
        if not 0 <= strength < 1:
            raise ValueError('Persistence mixture must be in [0,1)')
        hot=torch.nn.functional.one_hot((x*2+2).long(),5).permute(0,3,1,2)
        p=(1-strength)*p+strength*hot
    return p


def sample_categories(p, generator):
    import torch
    u=torch.rand(p.shape[0],*p.shape[2:],generator=generator,device=p.device,dtype=p.dtype)
    return ((u[:,None] > p.cumsum(1)[:,:4]).sum(1).float()-2)/2


def choose_strength(strengths, losses, baseline, delta, tolerance):
    """Nearest-grid selection (regression tests only); tuning uses match_strength."""
    if not strengths or len(strengths)!=len(losses) or not np.isfinite([*strengths,*losses,baseline,delta,tolerance]).all():
        raise ValueError('Finite aligned strength/loss grid required')
    if delta <= 0 or tolerance <= 0:
        raise ValueError('Positive degradation and tolerance required')
    i=int(np.argmin(np.abs(np.array(losses)-baseline-delta)))
    gap=float(losses[i]-baseline)
    return dict(strength=float(strengths[i]), delta_nll=gap, target_delta=delta,
                match_error=abs(gap-delta), status='MATCHED' if abs(gap-delta)<=tolerance else 'UNMATCHED')


def match_strength(evaluate, grid, target, tolerance, max_iter=40, cache=None):
    """Coarse one-sided grid, then bracketed secant/bisection refinement.

    `grid` starts at strength 0 and runs monotonically away from it on the chosen
    side (signed values). `evaluate(s)` returns the tuning-split paired Delta NLL.
    The bracket is the first upward crossing of `target` along the grid. Refinement
    stops at |Delta-target| <= tolerance/4 or after max_iter evaluations. UNMATCHED
    means no bracket on the chosen side (or, in a pathological non-continuous case,
    refinement failed to reach tolerance); the reason is recorded. Strengths that
    improve NLL (Delta<0) can never satisfy a positive target.
    """
    if target <= 0 or tolerance <= 0 or max_iter < 1:
        raise ValueError('Positive target, tolerance and max_iter required')
    grid=[float(v) for v in grid]
    if len(grid) < 2 or not np.isfinite(grid).all() or grid[0] != 0.:
        raise ValueError('Finite grid starting at zero required')
    a=np.abs(grid)
    if not (np.diff(a) > 0).all() or len({np.sign(v) for v in grid[1:]}) != 1:
        raise ValueError('Grid must be one-sided and strictly increasing in |strength|')
    cache={} if cache is None else cache
    def f(v):
        v=float(v)
        if v not in cache:
            d=float(evaluate(v))
            if not math.isfinite(d):
                raise ValueError('Nonfinite Delta NLL')
            cache[v]=d
        return cache[v]
    d=[f(v) for v in grid]
    nonmonotone=bool((np.diff(d) < 0).any())
    out=dict(target_delta=float(target), tolerance=float(tolerance), nonmonotone_grid=nonmonotone,
             side='+' if grid[1] > 0 else '-')
    bracket=next((i for i in range(1, len(grid)) if d[i-1] < target <= d[i]), None)
    if bracket is None:
        i=int(np.argmin(np.abs(np.array(d)-target)))
        out.update(strength=grid[i], delta_nll=d[i], match_error=abs(d[i]-target), status='UNMATCHED',
                   reason='NO_BRACKET_ON_CHOSEN_SIDE', refinement_evaluations=0, converged=False,
                   max_grid_delta=float(max(d)))
        return out
    lo, hi=grid[bracket-1], grid[bracket]; dlo, dhi=d[bracket-1], d[bracket]
    tried=[(lo, dlo), (hi, dhi)]; n=0
    while min(abs(x[1]-target) for x in tried) > tolerance/4 and n < max_iter:
        w=hi-lo
        v=lo+(target-dlo)*w/(dhi-dlo) if dhi != dlo else lo+w/2
        if not (min(lo, hi)+.05*abs(w) <= v <= max(lo, hi)-.05*abs(w)) or n % 3 == 2:
            v=lo+w/2   # guaranteed shrink; also every third step against slow secant convergence
        dv=f(v); n+=1; tried.append((v, dv))
        if dv < target: lo, dlo=v, dv
        else: hi, dhi=v, dv
    v, dv=min(tried, key=lambda x: abs(x[1]-target))
    out.update(strength=float(v), delta_nll=float(dv), match_error=abs(dv-target), refinement_evaluations=n,
               converged=abs(dv-target) <= tolerance/4, bracket=[grid[bracket-1], grid[bracket]],
               status='MATCHED' if abs(dv-target) <= tolerance else 'UNMATCHED',
               reason=None if abs(dv-target) <= tolerance else 'REFINEMENT_DID_NOT_REACH_TOLERANCE')
    return out


def simulation_module(device):
    import torch
    sys.dont_write_bytecode=True
    d=torch.device(device)
    if d.type not in ('cpu','cuda') or (d.type=='cuda' and d.index is None):
        raise ValueError('Use explicit cpu or cuda:N device, never automatic GPU selection')
    # A separate module instance; assigning DEV affects only this process.
    spec=importlib.util.spec_from_file_location('_audit_sim',SIM_PY)
    S=importlib.util.module_from_spec(spec); spec.loader.exec_module(S); S.DEV=str(d)
    torch.set_num_threads(1)
    return S


def load_net(S, checkpoint):
    import torch
    net=S.Emu().to(S.DEV)
    net.load_state_dict(torch.load(checkpoint,map_location=S.DEV,weights_only=True))
    net.eval().requires_grad_(False)
    return net


def collect(args,out,S):
    import torch
    if args.L%2 or args.L<4 or args.L>24 or args.chains<3 or args.records<2 or args.gap<1 or args.burn<0:
        raise ValueError('Small-only even 4<=L<=24, chains>=3, records>=2, gap>=1, burn>=0 required')
    temps=np.array(args.temperatures)
    if not np.isfinite(temps).all() or (temps<=0).any() or len(set(temps))!=len(temps):
        raise ValueError('Unique positive temperatures required')
    B=len(temps)*args.chains
    T=np.repeat(temps,args.chains); ids={}
    for split in ('tune','heldout'):
        gen=S.make_gen(args.seed,'audit_g3',split)
        sm=S.IsingSim(args.L,T,0.,gen); state=sm.init(B,group=args.chains)
        for _ in range(args.burn): state=sm.step(state)
        xs=[]; ys=[]
        for _ in range(args.records):
            xs.append(S.coarse(state).cpu().numpy())
            for _ in range(S.TAU): state=sm.step(state)
            ys.append(S.coarse(state).cpu().numpy())
            for _ in range(args.gap): state=sm.step(state)
        chain_ids=np.tile(np.arange(B),args.records)
        np.savez_compressed(out/f'{split}.npz',x=np.concatenate(xs),y=np.concatenate(ys),
                            T=np.tile(T,args.records),chain=chain_ids)
        ids[split]=dict(seed=stream_seed(args.seed,'audit_g3',split),chains=B,
                        file_sha256=sha(out/f'{split}.npz'))
    save(out/'dataset.json',dict(task='source_NN',L=args.L,dt_sweeps=S.TAU,
                                source_Tc_prior='checkpoint source training included exact NN Tc',
                                split=ids,config=vars(args),status='PILOT_DATA',
                                note='Separate chain streams, correlated records within chains; no convergence claim.'))


def site_scores(net, data, direction, strength, device, batch_size=64):
    """Per-transition site-mean categorical NLL and Brier, same conditioning as legacy_core jobs.job_train."""
    import torch
    all_nll=[]; all_brier=[]
    with torch.no_grad():
        for i in range(0,len(data['x']),batch_size):
            x=torch.as_tensor(data['x'][i:i+batch_size],device=device)
            y=torch.as_tensor(data['y'][i:i+batch_size],device=device)
            T=torch.as_tensor(data['T'][i:i+batch_size],dtype=x.dtype,device=device)
            p=probabilities(net,x,T,direction,strength)
            target=(y*2+2).long()
            nll=-p.gather(1,target[:,None]).squeeze(1).clamp_min(1e-30).log().mean((1,2))
            onehot=torch.nn.functional.one_hot(target,5).permute(0,3,1,2)
            brier=((p-onehot)**2).sum(1).mean((1,2))
            all_nll.extend(nll.cpu().tolist()); all_brier.extend(brier.cpu().tolist())
    return np.array(all_nll), np.array(all_brier)


def paired_delta(variant, baseline, data):
    """Paired Delta (variant-baseline) on identical transitions with a chain-level SE.

    Records within a chain are correlated, so each chain contributes one mean paired
    difference. Chains run at fixed design temperatures, so the SE is stratified by
    temperature (the estimand is the design-weighted mean): SE^2=sum_t w_t^2 s_t^2/n_t.
    """
    diff=np.asarray(variant,float)-np.asarray(baseline,float)
    chain=np.asarray(data['chain']); T=np.asarray(data['T'],float)
    if diff.shape!=chain.shape:
        raise ValueError('Paired scores must align with transitions')
    var=0.; n_total=len(diff); n_chains=0
    for t in np.unique(T):
        sel=T==t; ids=np.unique(chain[sel])
        means=np.array([diff[sel&(chain==c)].mean() for c in ids])
        if len(means) < 2:
            raise ValueError('At least two chains per temperature required for a paired SE')
        w=sel.sum()/n_total; var+=w*w*means.var(ddof=1)/len(means); n_chains+=len(ids)
    return dict(delta=float(diff.mean()), paired_se=float(math.sqrt(var)), n_chains=n_chains)


def score(net, data, direction, strength, device, batch_size=64):
    nll, brier=site_scores(net,data,direction,strength,device,batch_size)
    return dict(nll=float(nll.mean()), brier=float(brier.mean()), n_transitions=len(nll),
                n_chains=int(len(np.unique(data['chain']))))


def read_dataset(path):
    manifest=json.loads((path/'dataset.json').read_text())
    if manifest['split']['tune']['seed']==manifest['split']['heldout']['seed']:
        raise ValueError('Split streams overlap')
    result={}
    for split in ('tune','heldout'):
        if sha(path/f'{split}.npz')!=manifest['split'][split]['file_sha256']:
            raise ValueError('Dataset changed after manifest')
        with np.load(path/f'{split}.npz',allow_pickle=False) as z:
            d={k:z[k] for k in ('x','y','T','chain')}
        if d['x'].shape!=d['y'].shape or d['x'].ndim!=3 or len(d['x'])!=len(d['T']) or len(d['x'])!=len(d['chain']):
            raise ValueError('Malformed transition data')
        if not all(np.isfinite(v).all() for v in d.values()) or (d['T']<=0).any():
            raise ValueError('Nonfinite data or nonpositive temperature')
        if not all(np.isin(d[k],[-1.,-.5,0.,.5,1.]).all() for k in ('x','y')):
            raise ValueError('Invalid coarse category')
        result[split]=d
    return result


GRID_MAX={'thermal':.6,'spatial':3.,'persistence':.6}


def lock_name(target):
    return f'lock_dnll{target:.4f}.json'


def tune(args,out,S):
    dataset=read_dataset(args.data); net=load_net(S,args.checkpoint)
    targets=args.targets
    base_scores={k:site_scores(net,d,'baseline',0.,S.DEV) for k,d in dataset.items()}
    base={k:dict(nll=float(v[0].mean()),brier=float(v[1].mean()),n_transitions=len(v[0]),
                 n_chains=int(len(np.unique(dataset[k]['chain'])))) for k,v in base_scores.items()}
    sign={'thermal':1. if args.thermal_sign=='+' else -1.,'spatial':1. if args.spatial_sign=='+' else -1.,'persistence':1.}
    grids={k:(sign[k]*np.linspace(0.,GRID_MAX[k],args.grid_points)).tolist() for k in GRID_MAX}
    caches={k:{} for k in grids}; se_cache={}
    def evaluator(direction):
        def ev(v):
            nll,_=site_scores(net,dataset['tune'],direction,v,S.DEV)
            r=paired_delta(nll,base_scores['tune'][0],dataset['tune']); se_cache[(direction,v)]=r['paired_se']
            return r['delta']
        return ev
    chosen={t:{} for t in targets}
    for direction,grid in grids.items():
        for t in targets:
            c=match_strength(evaluator(direction),grid,t,args.tolerance,args.max_refine,caches[direction])
            c['direction']=direction; c['tune_paired_se']=se_cache.get((direction,float(c['strength'])))
            nll,brier=site_scores(net,dataset['heldout'],direction,c['strength'],S.DEV)
            h=paired_delta(nll,base_scores['heldout'][0],dataset['heldout'])
            tol=max(args.tolerance,2*h['paired_se'])
            c.update(heldout=dict(nll=float(nll.mean()),brier=float(brier.mean()),delta_nll=h['delta'],
                                  paired_se=h['paired_se'],tolerance_used=tol,
                                  match_error=abs(h['delta']-t)),
                     heldout_delta_nll=h['delta'],heldout_paired_se=h['paired_se'],
                     heldout_status='MATCHED' if abs(h['delta']-t)<=tol else 'UNMATCHED')
            chosen[t][direction]=c
    curves={k:dict(zip(['strength','delta_nll','paired_se'],
                       map(list,zip(*sorted(((v,d,se_cache.get((k,v))) for v,d in caches[k].items()),key=lambda r:abs(r[0]))))))
            for k in caches}
    common=dict(checkpoint=str(args.checkpoint.resolve()),checkpoint_sha256=sha(args.checkpoint),
                dataset_manifest_sha256=sha(args.data/'dataset.json'),config=vars(args),
                baseline=base,grids=grids,tuning_curves=curves,targets=targets,
                status='LOCKED_PILOT',truth_access='source-small only; no large truth',
                note=('Selection uses tune only (grid + bracketed refinement on the fixed side); heldout '
                      'reports paired Delta NLL with stratified chain-level SE and never retunes. '
                      'Heldout MATCHED iff |Delta-target| <= max(tolerance, 2 SE).'))
    for t in targets:
        save(out/lock_name(t),dict(common,target_delta=t,variants=chosen[t]))


def _record_modes(field):
    import torch
    l=field.shape[-1]
    f=torch.fft.fft2(field)/(l*l)
    return torch.stack([torch.view_as_real(f[:,kx%l,ky%l]) for kx,ky in MODES],dim=1)


def read_locks(paths):
    """Load one or more tuning locks (one per Delta NLL target) from the same checkpoint and dataset."""
    locks=[json.loads(Path(p).read_text()) for p in paths]
    if len({(l['checkpoint'],l['checkpoint_sha256'],l['dataset_manifest_sha256']) for l in locks})!=1:
        raise ValueError('All locks must share checkpoint and dataset')
    targets=[l['target_delta'] for l in locks]
    if len(set(targets))!=len(targets):
        raise ValueError('Duplicate Delta NLL target across locks')
    variants={'baseline':{'direction':'baseline','strength':0.,'status':'BASELINE'}}
    for l in locks:
        for direction,v in l['variants'].items():
            variants[f'{direction}_d{l["target_delta"]:.4f}']=dict(v,direction=direction)
    return locks,variants


def rollout(args,out,S):
    import torch
    locks,variants=read_locks(args.lock)
    checkpoint=Path(locks[0]['checkpoint'])
    if sha(checkpoint)!=locks[0]['checkpoint_sha256']:
        raise ValueError('Checkpoint differs from tuning lock')
    if args.burn<0 or args.chains<3 or args.records<8 or args.stride<2 or args.stride%2 or args.burn%2:
        raise ValueError('chains>=3, records>=8, burn/stride multiples of two sweeps required')
    if any(L<8 or L%2 for L in args.sizes) or len(set(args.sizes))!=len(args.sizes):
        raise ValueError('Unique even sizes >=8 required')
    if not np.isfinite(args.temperatures).all() or min(args.temperatures)<=0:
        raise ValueError('Positive finite temperatures required')
    net=load_net(S,checkpoint)
    names=list(variants)+(['truth'] if args.with_truth else [])
    save(out/'rollout_lock.json',dict(config=vars(args),tuning_lock_sha256={str(p):sha(p) for p in args.lock},
                                     variants=variants,modes=MODES,
                                     note='source NN only; nominal time is two microscopic sweeps per emulator step.'))
    summaries=[]
    for L in args.sizes:
        for ti,T in enumerate(args.temperatures):
            for direction in names:
                begin=time.perf_counter(); g=S.make_gen(args.seed,'audit_g3_rollout',L,ti,direction)
                temps=torch.full((args.chains,),T,device=S.DEV)
                if direction=='truth':
                    sm=S.IsingSim(L,np.full(args.chains,T),0.,g); state=sm.init(args.chains); unit=1
                    step=sm.step; field=S.coarse
                else:
                    state=(torch.randint(0,5,(args.chains,L//2,L//2),generator=g,device=S.DEV).float()-2)/2
                    kinds=S.start_kind(args.chains); state[kinds==0]=1.; state[kinds==1]=-1.; unit=2
                    kind=variants[direction]['direction']; strength=variants[direction]['strength']
                    step=lambda x:sample_categories(probabilities(net,x,temps,kind,strength),g)
                    field=lambda x:x
                raw=np.empty((args.records,args.chains,len(MODES),2),np.float32); snapshots=[]
                with torch.no_grad():
                    for _ in range(args.burn//unit): state=step(state)
                    for j in range(args.records):
                        for _ in range(args.stride//unit): state=step(state)
                        y=field(state); raw[j]=_record_modes(y).cpu().numpy()
                        if j>=args.records-min(8,args.records): snapshots.append(y.cpu().numpy())
                m=raw[:,:,0,0].astype(float); m2=float((m*m).mean())
                name=f'{direction}_L{L}_T{ti}'
                np.savez_compressed(out/f'{name}.npz',a=raw,m=m,configurations=np.stack(snapshots))
                stats=mode_statistics(raw,args.stride,min(128,args.records//2-1))
                summaries.append(dict(name=name,direction=direction,kind='truth' if direction=='truth' else variants[direction]['direction'],L=L,T=T,m2=m2,
                                      U4=1-float((m**4).mean())/(3*m2*m2) if m2>0 else None,
                                      rank_rhat_m=rank_rhat(m),rank_rhat_m2=rank_rhat(m*m),
                                      mode_statistics=stats,wall_seconds=time.perf_counter()-begin,
                                      seed=stream_seed(args.seed,'audit_g3_rollout',L,ti,direction),
                                      raw_sha256=sha(out/f'{name}.npz')))
                save(out/f'{name}.json',summaries[-1])
    references={(r['L'],r['T']):r for r in summaries if r['direction']=='truth'}
    comparisons=[]
    for row in summaries:
        ref=references.get((row['L'],row['T']))
        if row['direction']=='truth' or ref is None: continue
        modes=[]
        for a,b in zip(row['mode_statistics']['modes'],ref['mode_statistics']['modes']):
            c=dict(mode=a['mode'],pred_status=a['status'],truth_status=b['status'],
                   abs_log_power=abs(math.log(a['power']/b['power'])) if min(a['power'],b['power'])>0 else None)
            if a['rho'] is not None and b['rho'] is not None:
                c['acf_shape']=acf_error(a['rho'],b['rho'],args.stride,args.stride)
            modes.append(c)
        mixed=all(np.isfinite(r[k]) and r[k]<1.01 for r in (row,ref) for k in ('rank_rhat_m','rank_rhat_m2'))
        comparisons.append(dict(name=row['name'],reference=ref['name'],clock='nominal_two_sweep',
                                abs_U4=abs(row['U4']-ref['U4']) if row['U4'] is not None and ref['U4'] is not None else None,
                                relative_m2=abs(row['m2']/ref['m2']-1) if ref['m2']>0 else None,
                                rank_mixing_passed=mixed,modes=modes,
                                target_delta=variants[row['direction']].get('target_delta'),
                                tuning_match=variants[row['direction']]['status'],
                                heldout_match=variants[row['direction']].get('heldout_status','BASELINE')))
    save(out/'results.json',dict(status='PILOT_COMPLETE',units=summaries,comparisons=comparisons,
                                note='Differences are descriptive even when unresolved. Rank checks alone do not certify mixing. No publication or certificate verdict.'))


def parse_targets(text):
    vals=[float(v) for v in str(text).split(',') if v.strip()]
    if not vals or not all(math.isfinite(v) and v>0 for v in vals) or len(set(vals))!=len(vals):
        raise argparse.ArgumentTypeError('Unique positive finite targets required')
    return vals


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    for name in ('collect','tune','rollout'):
        q=sub.add_parser(name)
        q.add_argument('--output',type=Path,required=True)
        q.add_argument('--execute',action='store_true')
        q.add_argument('--device',help='Required on execution: cpu or cuda:N')
        q.add_argument('--seed',type=int,default=2026100801)
        if name in ('collect','rollout'):
            q.add_argument('--temperatures',type=float,nargs='+',default=[2.2,2.3,2.4])
            q.add_argument('--chains',type=int,default=24)
            if name=='collect':
                q.add_argument('--burn',type=int,default=3000,
                               help='Microscopic sweeps before recording. Default 3000 matches the L16 burn-in of '
                                    'jobs.job_train; lower values are for wiring tests only and are recorded.')
            else:
                q.add_argument('--burn',type=int,default=256,help='Microscopic sweeps; PILOT ONLY')
            q.add_argument('--records',type=int,default=32 if name=='collect' else 256)
        if name=='collect':
            q.add_argument('--L',type=int,default=16)
            q.add_argument('--gap',type=int,default=16,help='Sweeps between collected transition pairs')
        elif name=='tune':
            q.add_argument('--data',type=Path,required=True)
            q.add_argument('--checkpoint',type=Path,required=True)
            q.add_argument('--targets',type=parse_targets,default=[.01,.03],
                           help='Comma-separated Delta NLL targets (nats/site); one lock_dnll<target>.json each')
            q.add_argument('--tolerance',type=float,default=.002)
            q.add_argument('--grid-points',type=int,default=31)
            q.add_argument('--max-refine',type=int,default=40,help='Max refinement evaluations per target')
            q.add_argument('--thermal-sign',choices=['+','-'],default='+',help='Fixed side of the input-T shift')
            q.add_argument('--spatial-sign',choices=['+','-'],default='+',help='Fixed side of the neighbour tilt')
        else:
            q.add_argument('--lock',type=Path,nargs='+',required=True,help='One or more tuning locks')
            q.add_argument('--sizes',type=int,nargs='+',default=[16,32])
            q.add_argument('--stride',type=int,default=8,help='Microscopic sweeps, must be divisible by two')
            q.add_argument('--with-truth',action='store_true',help='Independent NN evaluation-only reference')
    return p


def main(argv=None):
    p=parser(); args=p.parse_args(argv)
    if not args.execute:
        print(json.dumps(clean({k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}),indent=2))
        return
    if not args.device: p.error('--execute requires explicit --device')
    if args.command=='tune' and (args.grid_points<3 or args.max_refine<1 or args.tolerance<=0):
        p.error('--grid-points >=3, --max-refine >=1 and positive --tolerance required')
    # Make argparse config JSON-safe before any output write.
    serial=clean(vars(args))
    inputs=[Path(__file__),Path(__file__).with_name('metrics.py'),SIM_PY]
    if args.command=='tune': inputs += [args.checkpoint,args.data/'dataset.json',args.data/'tune.npz',args.data/'heldout.npz']
    if args.command=='rollout': inputs += [*args.lock,Path(json.loads(args.lock[0].read_text())['checkpoint'])]
    hashes={str(v.resolve()):sha(v) for v in inputs}
    S=simulation_module(args.device)
    out=new_output(args.output); begin=time.perf_counter()
    import torch
    save(out/'manifest.json',dict(start_utc=datetime.now(timezone.utc).isoformat(),config=serial,
                                  input_sha256=hashes,torch_version=torch.__version__,
                                  python_version=sys.version,interpreter=sys.executable,
                                  numpy_version=np.__version__,status='STARTED'))
    # clean() understands Paths in nested config through this explicit conversion.
    try:
        {'collect':collect,'tune':tune,'rollout':rollout}[args.command](args,out,S)
    except BaseException as exc:
        save(out/'status.json',dict(status='FAILED_OR_INTERRUPTED',error=repr(exc),wall_seconds=time.perf_counter()-begin))
        raise
    changes=[p for p,h in hashes.items() if sha(p)!=h]
    save(out/'status.json',dict(status='SOURCE_CHANGED' if changes else 'COMPLETED',
                               source_changes=changes,wall_seconds=time.perf_counter()-begin))


if __name__=='__main__':
    main()
