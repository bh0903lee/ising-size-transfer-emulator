"""Frozen, no-refit h and mesh sensitivity matrix; model outputs only."""
import numpy as np
from phi6_deps import proto,strat_resample
from phi6_fit import stationary
from phi6_model import Phi6Kernel
from phi6_data import moments


def static_uncertainty(a,b,nb=100):
    rs=np.random.RandomState(20261026);draws=[]
    for _ in range(nb):
        i=strat_resample(rs,a['m'].shape[1]);j=strat_resample(rs,b['m'].shape[1])
        ma=moments(a['m'][:,i],a['ec_series'][:,i],a['q_series'][:,i]);mb=moments(b['m'][:,j],b['ec_series'][:,j],b['q_series'][:,j])
        draws.append([ma[k]-mb[k] for k in ('lm2','U4','ec')])
    sd=np.std(draws,axis=0,ddof=1)
    return {k:dict(point=a[k]-b[k],ci95=[a[k]-b[k]-1.96*s,a[k]-b[k]+1.96*s],
                   upper_abs=abs(a[k]-b[k])+1.96*s) for k,s in zip(('lm2','U4','ec'),sd)}


def run(theta,cfg,sizes,periodic,smoke=False,save_arrays=None):
    if smoke and any(L>48 for L in sizes):
        raise ValueError('smoke must not reach L128')
    rows=[]
    for L in sizes:
        for T in cfg['convergence_temperatures']:
            for kind in ('h','mesh'):
                a=stationary(theta,L,T,cfg,('convergence',L,T,kind,'base'))
                b=stationary(theta,L,T,cfg,('convergence',L,T,kind,'refined'),
                             refinement=2 if kind=='mesh' else 1,h=cfg['h']/2)
                if save_arrays is not None:
                    for label,r in [('base',a),('refined',b)]:
                        save_arrays(f'convergence_L{L}_T{T}_{kind}_{label}',
                                    dict(m=r['m'],ec=r['ec_series'],q2=r['q_series'],L=L,T=T,
                                         effective_dt=r['effective_dt']))
                errors=static_uncertainty(a,b)
                refined=b['effective_dt']<a['effective_dt']
                passed=all(v['upper_abs']<=cfg['convergence_tolerances'][k] for k,v in errors.items()) and a['rhat']<1.1 and b['rhat']<1.1 and refined
                rows.append(dict(L=L,T=T,kind=kind,errors=errors,actual_dt=[a['effective_dt'],b['effective_dt']],
                                 step_reduced=bool(refined),passed=bool(passed)))
        # Includes every period of the declared drive, with one final cycle reported.
        runs={};dts={}
        for name,h,q in [('base',cfg['h'],1),('half',cfg['h']/2,1),('mesh',cfg['h']/2,2)]:
            model=Phi6Kernel(theta,cfg['Tc'],h,q,cfg['max_substeps'])
            runs[name]=proto.run_protocol('kernel',model,L,periodic,cfg['chains'],periodic.get('burn',cfg['drive_burn']),('b3-convergence',L,name))
            dts[name]=model.max_effective_dt
            if save_arrays is not None:
                save_arrays(f'convergence_L{L}_periodic_{name}',runs[name])
        sel=proto.cycle_of(runs['base']['t'],periodic)==periodic['n_periods']-1
        for name in ('half','mesh'):
            a,b=runs['base'],runs[name]
            err=proto.errors(periodic,a['T'][sel],(a['m'][sel]**2).mean(1),a['ec'][sel].mean(1),
                             (b['m'][sel]**2).mean(1),b['ec'][sel].mean(1),cfg['Tc'])
            rs=np.random.RandomState(20261026);boots=[]
            for _ in range(100):
                i=strat_resample(rs,a['m'].shape[1]);j=strat_resample(rs,b['m'].shape[1])
                boots.append(proto.errors(periodic,a['T'][sel],(a['m'][sel][:,i]**2).mean(1),a['ec'][sel][:,i].mean(1),
                                          (b['m'][sel][:,j]**2).mean(1),b['ec'][sel][:,j].mean(1),cfg['Tc']))
            upper={k:err[k]+1.96*np.std([x[k] for x in boots],ddof=1) for k in ('E_m2','E_ec')}
            rows.append(dict(L=L,kind='periodic_'+name,errors=err,upper95=upper,actual_dt=[dts['base'],dts[name]],
                             passed=bool(upper['E_m2']<=cfg['convergence_tolerances']['lm2'] and upper['E_ec']<=cfg['convergence_tolerances']['ec'] and dts[name]<dts['base'])))
    complete=set(sizes)=={8,24,128} and len(cfg['convergence_temperatures'])>=2
    return dict(rows=rows,complete_required_matrix=complete,passed=bool(complete and all(x['passed'] for x in rows) and not smoke),
                note='Chain-bootstrap pointwise 95% bounds, conditional on fitted parameters; mesh changes UV regularization. Smoke cannot satisfy production gate.')
