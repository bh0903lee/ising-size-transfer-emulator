"""No-refit h/mesh sensitivity with per-cell mixing and periodic stationarity."""
import numpy as np
from phi6_deps import proto
import phi6_fit as b3_fit
from phi6_convergence import static_uncertainty
from phi6_score import compare


def mixed(s,cfg):
    tau=s['tau'];ess=cfg['records']*cfg['chains']/(2*max(.5,tau)) if np.isfinite(tau) else 0.
    return dict(closed=s['closed'],tau=tau,rhat=s['rhat'],ess=ess,
                passed=bool(s['closed'] and np.isfinite(tau) and tau>0 and s['rhat']<1.1 and ess>=100))


def refinement(a,b):
    # Compare actual physical substeps at every temperature, never a global max.
    aa={r['T']:r for r in a};bb={r['T']:r for r in b}
    if not aa or set(aa)!=set(bb):return dict(passed=False,reason='temperature support differs or empty')
    failed=[t for t in aa if not bb[t]['physical_substep_sweeps']<aa[t]['physical_substep_sweeps'] or not bb[t]['effective_dt']<aa[t]['effective_dt']]
    return dict(passed=not failed,temperatures=len(aa),failed_temperatures=failed)


def run(theta,cfg,sizes,save_arrays,backend='cpu'):
    from pre_fit import use_cpu,use_cuda
    if backend not in ('cpu','cuda'):raise ValueError('unknown backend')
    Kernel=(use_cpu if backend=='cpu' else use_cuda)(cfg['contract_seed']);f=dict(cfg['fit'],**cfg['convergence_fit']);rows=[]
    p=next(x for x in cfg['protocols'] if x['name']=='hyst')
    for L in sizes:
        for T in f['convergence_temperatures']:
            for name,q in [('h',1),('mesh',2)]:
                a=b3_fit.stationary(theta,L,T,f,('convergence',cfg['contract_seed'],L,T,name,'base'))
                b=b3_fit.stationary(theta,L,T,f,('convergence',cfg['contract_seed'],L,T,name,'refined'),refinement=q,h=f['h']/2)
                for label,x in [('base',a),('refined',b)]:
                    save_arrays(f'static_L{L}_T{T}_{name}_{label}',dict(m=x['m'],ec=x['ec_series'],q2=x['q_series']))
                err=static_uncertainty(a,b,nb=cfg['nboot']);mix=[mixed(x,f) for x in (a,b)]
                dt=refinement(a['dt_table'],b['dt_table'])
                passed=all(e['upper_abs']<=f['convergence_tolerances'][k] for k,e in err.items()) and all(m['passed'] for m in mix) and dt['passed']
                rows.append(dict(L=L,T=T,kind=name,errors=err,mixing=mix,dt_check=dt,dt_tables=[a['dt_table'],b['dt_table']],passed=bool(passed)))
        runs={};dts={}
        for name,h,q in [('base',f['h'],1),('half',f['h']/2,1),('mesh',f['h']/2,2)]:
            k=Kernel(theta,f['Tc'],h,q,f['max_substeps'])
            r=proto.run_protocol('kernel',k,L,p,f['chains'],p['burn'],('b3-preconv',cfg['contract_seed'],L,name))
            runs[name]=r;dts[name]=list(k.step_dt_table.values());save_arrays(f'periodic_L{L}_{name}',r)
        # The scorer applies fixed window and stationarity to BOTH methods.
        for name in ('half','mesh'):
            r=compare(p,runs['base'],dict(phi6=runs[name],reference_repeat=runs['base']),f['Tc'],cfg['periodic'],nb=cfg['nboot'])
            cyc=r['cycles'];stat=bool(cyc.get('truth_test',{}).get('passed',False) and cyc['methods']['phi6'].get('stationary_test',{}).get('passed',False))
            # Use the full fixed window, not a selected favorable final cycle.
            sel=np.isin(proto.cycle_of(runs['base']['t'],p),np.arange(p['window_start'],p['n_periods']))
            from phi6_deps import strat_resample
            a,b=runs['base'],runs[name];rs=np.random.RandomState(cfg['search_seed']+cfg['contract_seed'])
            def metric(i,j):
                return proto.errors(p,a['T'][sel],(a['m'][sel][:,i]**2).mean(1),a['ec'][sel][:,i].mean(1),
                                    (b['m'][sel][:,j]**2).mean(1),b['ec'][sel][:,j].mean(1),f['Tc'])
            point=metric(np.arange(f['chains']),np.arange(f['chains']))
            boots=[metric(strat_resample(rs,f['chains']),strat_resample(rs,f['chains'])) for _ in range(cfg['nboot'])]
            upper={k:point[k]+1.96*np.std([v[k] for v in boots],ddof=1) for k in ('E_m2','E_ec')}
            dt=refinement(dts['base'],dts[name]);passed=stat and dt['passed'] and upper['E_m2']<=f['convergence_tolerances']['lm2'] and upper['E_ec']<=f['convergence_tolerances']['ec']
            rows.append(dict(L=L,kind='periodic_'+name,upper95=upper,stationary=stat,stationarity=cyc,dt_check=dt,dt_tables=[dts['base'],dts[name]],passed=bool(passed)))
    return dict(rows=rows,small_matrix_complete=set(sizes)=={8,24},full_matrix_complete=set(sizes)=={8,24,128},
                passed=bool(rows and all(r['passed'] for r in rows)),
                scope='small_convergence' if 128 not in sizes else 'full_convergence',
                note='Mesh changes UV regularization; pointwise conditional chain-bootstrap intervals.')
