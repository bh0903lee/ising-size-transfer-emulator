"""Fixed multi-fidelity search on L8/16, followed by full-contract evaluation.

Search approximations do not change final adequacy tolerances. Drive prefixes
are fitting data only. Nothing in this module reads a held-out reference.
"""
import copy
import time
import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc
import phi6_fit as fitlib
from phi6_model import DEFAULT, STATIC, KINETIC


def use_cpu(seed):
    from phi6_cpu import Phi6Kernel
    from phi6_deps import gen
    class Kernel(Phi6Kernel):
        def __init__(self,*a,**kw):
            super().__init__(*a,contract_seed=seed,**kw)
    fitlib.Phi6Kernel=Kernel
    fitlib.gen=lambda *labels:gen('preproduction',seed,*labels)
    return Kernel


def use_cuda(seed):
    from phi6_model import Phi6Kernel
    from phi6_deps import gen,DEV
    if DEV!='cuda':raise ValueError('target CUDA backend requires assigned CUDA environment')
    fitlib.Phi6Kernel=Phi6Kernel
    fitlib.gen=lambda *labels:gen('preproduction',seed,*labels)
    return Phi6Kernel


def subset(targets,drives,cfg):
    ts=cfg['search_temperatures']; eq=[]
    for L in (8,16):
        cells=[c for c in targets['eq'] if c['L']==L]
        eq += [c for c in cells if c['tag']=='eq_wide' and any(abs(c['T']-t)<1e-5 for t in ts)]
        fine=[c for c in cells if c['tag']=='eq_fine']
        if fine: eq.append(fine[len(fine)//2])
    if len(eq)!=2*(len(ts)+1) or len({(c['L'],c['T'],c['tag']) for c in eq})!=len(eq):
        raise ValueError('fixed search cells missing/duplicated')
    short=[]
    from phi6_deps import proto
    for L,p,r in drives:
        pp=dict(p,n_periods=cfg['search_periods'],burn=cfg['search_fit']['drive_burn'])
        pp.pop('window_start',None) # fitting prefix has no area/window gate
        _,rec,t=proto.schedule(pp)
        rr={k:v[:len(t)] for k,v in r.items()}
        if not np.array_equal(rr['t'],t):raise ValueError('prefix schedule mismatch')
        short.append((L,pp,rr))
    return dict(eq=eq,quench=targets['quench']),short


def run(targets,drives,cfg,record,save_arrays):
    use_cpu(cfg['contract_seed'])
    start=time.monotonic(); theta=dict(DEFAULT); history=[]; optimizers=[]
    st,sd=subset(targets,drives,cfg)
    base=cfg['fit']; search=dict(base,**cfg['search_fit'])
    def deadline():
        if time.monotonic()-start>=cfg['fit_seconds']:
            raise TimeoutError('fixed fitting budget exhausted; no promotion')
    for stage,keys,parts in [('static',STATIC,('static',)),('kinetic',KINETIC,('kinetic','drive')),('joint',STATIC+KINETIC,('static','kinetic','drive'))]:
        deadline(); logkeys={'gamma0','c6','kappa'}
        transform=lambda k,v:np.log(v) if k in logkeys else v
        lo=np.array([transform(k,base['box'][k][0]) for k in keys]); hi=np.array([transform(k,base['box'][k][1]) for k in keys])
        def objective(z):
            deadline();vals=lo+np.asarray(z)*(hi-lo)
            th=dict(theta,**{k:float(np.exp(v) if k in logkeys else v) for k,v in zip(keys,vals)})
            try:
                ev=fitlib.evaluate(th,st,sd,search,('search',cfg['contract_seed'],stage),parts)
                loss=ev['loss'];error=None
            except (FloatingPointError,RuntimeError,OverflowError) as e:
                loss=1e8;error=str(e)
            row=dict(stage=stage,theta=th,loss=loss,error=error,elapsed_s=time.monotonic()-start)
            history.append(row);record(row);deadline();return loss
        z0=np.clip((np.array([transform(k,theta[k]) for k in keys])-lo)/(hi-lo),0,1)
        spec=cfg['search'][stage]
        proposals=[z0]+list(qmc.Sobol(len(keys),scramble=True,seed=cfg['search_seed']+cfg['contract_seed']).random_base2(spec['sobol_power']))
        scores=[objective(x) for x in proposals]
        if not any(np.isfinite(v) and v<1e8 for v in scores):
            raise RuntimeError(f'all fixed {stage} starts failed numerically')
        opt=minimize(objective,proposals[int(np.argmin(scores))],method='Nelder-Mead',bounds=[(0.,1.)]*len(keys),
                     options=dict(maxfev=spec['maxfev'],xatol=.01,fatol=.02))
        selected=min((r for r in history if r['stage']==stage),key=lambda x:x['loss'])
        theta=copy.deepcopy(selected['theta'])
        status=dict(stage=stage,success=bool(opt.success),message=str(opt.message),evaluations=int(opt.nfev))
        optimizers.append(status);record(status)
    deadline()
    final=fitlib.evaluate(theta,targets,drives,base,('final',cfg['contract_seed']),save_arrays=save_arrays)
    deadline()
    edge={k:min((theta[k]-v[0])/(v[1]-v[0]),(v[1]-theta[k])/(v[1]-v[0]))<.02 for k,v in base['box'].items()}
    final['gates'].update(box_edges=edge,optimizer_converged=all(o['success'] for o in optimizers))
    final['gates']['passed']=bool(final['gates']['passed'] and not any(edge.values()) and final['gates']['optimizer_converged'])
    return dict(theta=theta,final=final,optimizers=optimizers,fit_s=time.monotonic()-start,
                history_evaluations=len(history),full_static_cells=len(targets['eq']),
                search_cost_rejections=sum(bool(r['error'] and 'substep cost cap' in r['error']) for r in history),
                search_numerical_failures=sum(bool(r['error'] and 'substep cost cap' not in r['error']) for r in history),
                qualification='PASSED' if final['gates']['passed'] else 'FAILED',
                note='Fixed L8/16 multi-fidelity search; full data final evaluation; no L24 refit.')
