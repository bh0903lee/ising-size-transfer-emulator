"""Prespecified simulation fit; never accepts L24 as a fitting datum.

Loss denominators are fixed scientific tolerances, not noisy fitted standard
errors. Missing/unclosed tau terms incur a penalty and fail adequacy gates.
"""
import math
import time
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import qmc
from phi6_deps import proto, gen, DEV, tau_int, split_rhat
from phi6_model import Phi6Kernel, DEFAULT, STATIC, KINETIC
from phi6_data import moments


def initial(B,L,label):
    g=gen('b3',label,'initial',L)
    x=(torch.randint(0,5,(B,L//2,L//2),device=DEV,generator=g).float()-2)/2
    x[torch.arange(B,device=DEV)%3==0]=1
    x[torch.arange(B,device=DEV)%3==1]=-1
    return x


@torch.no_grad()
def stationary(theta,L,T,cfg,label,refinement=1,h=None):
    B=cfg['chains']; x=initial(B,L,label)
    g=gen('b3',label,'eq',L,float(T)); temp=torch.full((B,),float(T),device=DEV)
    model=Phi6Kernel(theta,cfg['Tc'],cfg['h'] if h is None else h,refinement,cfg['max_substeps'])
    ms,es,qs=[],[],[]
    for k in range(cfg['burn']+cfg['records']):
        x=model.step(x[:,None],temp,g)
        if k>=cfg['burn']:
            ms.append(x.mean((1,2)).cpu().numpy()); es.append((-(x*(x.roll(1,1)+x.roll(1,2))).mean((1,2))).cpu().numpy())
            qs.append((x*x).mean((1,2)).cpu().numpy())
    m,e,q=np.asarray(ms),np.asarray(es),np.asarray(qs)
    tau,closed=tau_int(m*m)
    return dict(**moments(m,e,q),tau=float(tau),closed=bool(closed),rhat=float(split_rhat(m*m)),
                m=m,ec_series=e,q_series=q,acceptance=model.acceptance_sum/max(1,model.steps),effective_dt=model.max_effective_dt,
                dt_table=list(getattr(model,'step_dt_table',{}).values()))


@torch.no_grad()
def quench(theta,cell,cfg,label):
    # Same allowed *initial-condition distribution*, independent model RNG stream.
    B=min(cfg['chains'],len(cell['initial']))
    x=torch.as_tensor(cell['initial'][:B],device=DEV)
    T=torch.full((B,),cell['T'],device=DEV)
    g=gen('b3',label,'quench',cell['L'])
    model=Phi6Kernel(theta,cfg['Tc'],cfg['h'],max_substeps=cfg['max_substeps'])
    ms=[]
    for _ in range(min(cfg['quench_blocks'],len(cell['m'])-1)):
        x=model.step(x[:,None],T,g); ms.append(x.mean((1,2)).cpu().numpy())
    return np.asarray(ms)


def adequacy(residuals, tau_support, finite=True):
    """Each observable RMS<=1 and max<=3, with >=80% closed tau at each size."""
    report={}
    for name,values in residuals.items():
        a=np.asarray(values,float)
        report[name]=dict(n=len(a),rms=float(np.sqrt(np.mean(a*a))) if len(a) else None,
                          maximum=float(np.max(np.abs(a))) if len(a) else None)
    required=('lm2','U4','ec','q2','quench','tau','drive')
    passed=finite and all(report.get(k,{}).get('n',0)>0 and report[k]['rms']<=1 and report[k]['maximum']<=3 for k in required)
    passed=passed and set(tau_support)=={8,16} and all(v['eligible']>0 and v['closed']/v['eligible']>=.8 for v in tau_support.values())
    return dict(passed=bool(passed),by_observable=report,tau_support=tau_support)


def evaluate(theta,targets,drives,cfg,label,parts=('static','kinetic','drive'),save_arrays=None):
    if {c['L'] for c in targets['eq']+targets['quench']} - {8,16} or any(L not in (8,16) for L,_,_ in drives):
        raise ValueError('L24 is never a fit input, including static/mobility selection')
    scales=cfg['scales']; residuals={k:[] for k in ('lm2','U4','ec','q2','quench','tau','drive')}
    support={L:dict(eligible=0,closed=0) for L in (8,16)}
    cells=[];data_mixing=[];model_mixing=[]
    if 'static' in parts or 'kinetic' in parts:
        for cell in targets['eq']:
            pred=stationary(theta,cell['L'],cell['T'],cfg,(label,cell['tag']))
            if save_arrays is not None:
                save_arrays(f"fit_final_{cell['tag']}_L{cell['L']}_T{cell['T']}",
                            dict(m=pred['m'],ec=pred['ec_series'],q2=pred['q_series'],L=cell['L'],T=cell['T']))
            data_ok=cell['closed'] and math.isfinite(cell['tau']) and cell['tau']>0 and cell['rhat']<1.1 and cell['nframes']*cell['chains']/(2*max(cell['tau'],.5))>=100
            model_ok=pred['closed'] and math.isfinite(pred['tau']) and pred['tau']>0 and pred['rhat']<1.1 and cfg['records']*cfg['chains']/(2*max(pred['tau'],.5))>=100
            data_mixing.append(bool(data_ok));model_mixing.append(bool(model_ok))
            if 'static' in parts:
                for k in ('lm2','U4','ec','q2'):
                    residuals[k].append((pred[k]-cell[k])/scales[k])
            if 'kinetic' in parts and cell['closed'] and math.isfinite(cell['tau']) and cell['tau']>0:
                support[cell['L']]['eligible']+=1
                ok=pred['closed'] and math.isfinite(pred['tau']) and pred['tau']>0 and pred['rhat']<1.1
                support[cell['L']]['closed']+=int(ok)
                residuals['tau'].append(math.log(pred['tau']/cell['tau'])/scales['tau'] if ok else 20.)
            cells.append(dict(L=cell['L'],T=cell['T'],tag=cell['tag'],model={k:pred[k] for k in ('lm2','U4','ec','q2','tau','closed','rhat','acceptance')}))
    if 'kinetic' in parts:
        for cell in targets['quench']:
            m=quench(theta,cell,cfg,label); k=np.unique(np.geomspace(1,len(m),min(16,len(m))).round().astype(int))
            if save_arrays is not None:
                save_arrays(f"fit_final_quench_L{cell['L']}",dict(m=m,t=2*np.arange(1,len(m)+1),T=cell['T']))
            a=(m*m).mean(1)[k-1]; b=(cell['m'][k]**2).mean(1)
            if (a<=0).any() or (b<=0).any():
                raise FloatingPointError('zero quench moment')
            residuals['quench'].extend((np.log(a/b)/scales['quench']).tolist())
    if 'drive' in parts:
        for L,p,reference in drives:
            model=Phi6Kernel(theta,cfg['Tc'],cfg['h'],max_substeps=cfg['max_substeps'])
            pred=proto.run_protocol('kernel',model,L,p,cfg['chains'],p.get('burn',cfg['drive_burn']),('b3',label,'drive'))
            if save_arrays is not None:
                save_arrays(f"fit_final_drive_{p['name']}_L{L}",pred)
            err=proto.errors(p,reference['T'],(pred['m']**2).mean(1),pred['ec'].mean(1),
                             (reference['m']**2).mean(1),reference['ec'].mean(1),cfg['Tc'])
            residuals['drive'].extend([err['E_m2']/scales['drive'],err['E_ec']/scales['ec']])
    active=[np.mean(np.square(v)) for v in residuals.values() if v]
    if not active or not np.isfinite(active).all():
        raise FloatingPointError('invalid simulation objective')
    gates=adequacy(residuals,support)
    gates['data_mixing_passed']=bool(data_mixing and all(data_mixing))
    gates['model_mixing_passed']=bool(model_mixing and all(model_mixing))
    gates['passed']=gates['passed'] and gates['data_mixing_passed'] and gates['model_mixing_passed']
    return dict(loss=float(np.mean(active)),residuals=residuals,cells=cells,gates=gates)


def fit(targets,drives,cfg,record,save_arrays=None):
    """Static -> mobility -> joint; fixed boxes, CRN, fresh final evaluation.
    Budget exhaustion is a terminal diagnostic, not a silent best-so-far success.
    """
    start=time.monotonic(); theta=dict(DEFAULT); history=[]; optimizers=[]
    stages=[('static',STATIC,('static',)),('kinetic',KINETIC,('kinetic','drive')),('joint',STATIC+KINETIC,('static','kinetic','drive'))]
    for stage,keys,parts in stages:
        budget=cfg['search'][stage]
        lo=np.array([cfg['box'][k][0] for k in keys]); hi=np.array([cfg['box'][k][1] for k in keys])
        def objective(z):
            if time.monotonic()-start>cfg['max_fit_seconds']:
                raise TimeoutError('fixed fit budget exhausted')
            th=dict(theta,**dict(zip(keys,lo+np.asarray(z)*(hi-lo))))
            try:
                r=evaluate(th,targets,drives,cfg,('crn',stage),parts); loss=r['loss']; error=None
            except (FloatingPointError,RuntimeError) as e:
                loss=1e8; error=str(e)
            row=dict(stage=stage,theta=th,loss=loss,error=error,elapsed_s=time.monotonic()-start)
            history.append(row); record(row)
            return loss
        z0=np.clip((np.array([theta[k] for k in keys])-lo)/(hi-lo),0,1)
        candidates=[z0]+list(qmc.Sobol(len(keys),scramble=True,seed=cfg['search_seed']).random_base2(budget['sobol_power']))
        losses=[objective(z) for z in candidates]
        best=int(np.argmin(losses))
        result=minimize(objective,candidates[best],method='Nelder-Mead',bounds=[(0.,1.)]*len(keys),
                        options=dict(maxfev=budget['maxfev'],xatol=1e-3,fatol=1e-3))
        stage_rows=[x for x in history if x['stage']==stage]
        theta=dict(min(stage_rows,key=lambda x:x['loss'])['theta'])
        record(dict(stage=stage,optimizer_success=bool(result.success),optimizer_message=str(result.message)))
        optimizers.append(dict(stage=stage,success=bool(result.success),message=str(result.message)))
    final=evaluate(theta,targets,drives,cfg,'independent-final',save_arrays=save_arrays)
    edge={k: min((theta[k]-v[0])/(v[1]-v[0]),(v[1]-theta[k])/(v[1]-v[0]))<.02 for k,v in cfg['box'].items()}
    final['gates']['box_edges']=edge
    final['gates']['optimizer_converged']=all(x['success'] for x in optimizers)
    final['gates']['passed']=final['gates']['passed'] and not any(edge.values()) and final['gates']['optimizer_converged']
    return dict(theta=theta,final=final,fit_s=time.monotonic()-start,history_evaluations=len(history),
                optimizers=optimizers,
                note='Fresh RNG evaluation; no automatic box widening, no L24 refit.')
