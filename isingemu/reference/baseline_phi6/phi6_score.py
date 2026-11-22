"""Adapters to the frozen driven-protocol estimators. No rewritten cycle/window/floor formulas.

This module accepts arrays, never paths. It cannot unlock target data.
"""
import numpy as np
from phi6_deps import proto, strat_resample, strat_halves

EXPECTED_PROTOCOLS={'kz_lin_r400','kz_lin_r1000','kz_lin_r2500','kz_lin_r6000','pow3','pulse','hyst','hystslow','slowramp','smallpulse'}


def compare(p,reference,predictions,Tc,pcfg,nb=200,seed=20261026,comparators=None,pilot=None):
    if nb < 2 or 'phi6' not in predictions or len(predictions)<2:
        raise ValueError('at least two bootstrap draws and named prediction/comparator required')
    if p['kind']=='periodic' and ('window_start' not in p or not 0<=p['window_start']<p['n_periods']):
        raise ValueError('a valid prespecified periodic window is required')
    if reference['t'].ndim != 1 or reference['T'].shape != reference['t'].shape:
        raise ValueError('invalid reference time axis')
    rs=np.random.RandomState(seed); B=reference['m'].shape[1]
    if B<6 or B%3:
        raise ValueError('the stratified bootstrap requires complete initial-condition triples')
    for x in list(predictions.values()) + [reference]:
        if not np.array_equal(x['t'],reference['t']) or not np.allclose(x['T'],reference['T'],rtol=0,atol=1e-7):
            raise ValueError('schedule mismatch')
        if x['m'].ndim != 2 or x['m'].shape[0]!=len(reference['t']) or x['m'].shape != x['ec'].shape or x['m'].shape[1]<6 or x['m'].shape[1]%3:
            raise ValueError('bad per-chain prediction arrays')
        if not np.isfinite(x['m']).all() or not np.isfinite(x['ec']).all() or np.any((x['m']**2).mean(1)<=0):
            raise ValueError('nonfinite/zero moments; not silently floored')
    def errors(ti,ki):
        mt=(reference['m'][:,ti]**2).mean(1); et=reference['ec'][:,ti].mean(1)
        return {n:proto.errors(p,reference['T'],(x['m'][:,ki[n]]**2).mean(1),x['ec'][:,ki[n]].mean(1),mt,et,Tc) for n,x in predictions.items()}
    point=errors(np.arange(B),{n:np.arange(x['m'].shape[1]) for n,x in predictions.items()})
    boots=[errors(strat_resample(rs,B),{n:strat_resample(rs,x['m'].shape[1]) for n,x in predictions.items()}) for _ in range(nb)]
    summary={n:{k:dict(point=v,se=float(np.std([b[n][k] for b in boots],ddof=1))) for k,v in r.items()} for n,r in point.items()}
    pairs={}
    for n in predictions:
        if n=='phi6':
            continue
        d=point['phi6']['E_m2']-point[n]['E_m2']
        sd=float(np.std([b['phi6']['E_m2']-b[n]['E_m2'] for b in boots],ddof=1))
        pairs[n]=dict(point=d,ci95=[d-1.96*sd,d+1.96*sd])
    floors=[]
    for _ in range(100):
        a,b=strat_halves(rs,B)
        floors.append(proto.errors(p,reference['T'],(reference['m'][:,a]**2).mean(1),reference['ec'][:,a].mean(1),
                                  (reference['m'][:,b]**2).mean(1),reference['ec'][:,b].mean(1),Tc))
    noise={k:dict(half_split=float(np.nanmean([f[k] for f in floors])),
                  rollout=float(np.nanmean([f[k] for f in floors]))/np.sqrt(2),
                  point=float(np.nanmean([f[k] for f in floors]))/2) for k in floors[0]}
    out=dict(summary=summary,paired_E_phi6_minus_emu=pairs,noise_floor=noise)
    if p['kind']=='periodic':
        # Frozen cycles_report expects a quasi-static relax energy diagnostic.
        # For SMALL validation alone provide an explicitly labelled diagnostic
        # proxy; it is not a fitted/scored classical comparator or a gate input.
        Q=comparators
        proxy=Q is None
        if proxy:
            Q={'relax':dict(m2=(reference['m']**2).mean(1),ec=reference['ec'].mean(1))}
        pairs_area={}
        for name in predictions:
            if name=='phi6':
                continue
            c=proto.cycles_report(p,reference,reference if pilot is None else pilot,predictions,Q,np.random.RandomState(seed),nb,pcfg,
                                   dict(protocol=p['name'],L=24,metric='A_m_rel',pair=[name,'phi6']))
            pairs_area[name]=c['primary']
            out['cycles']=c
        if proxy:
            out['cycles']['quasi_static_control_area']={'status':'not evaluated: no quasi-static comparator in small-system gate'}
            out['cycles']['methods'].pop('relax',None)
        out['paired_area_emu_minus_phi6']=pairs_area
        out['pilot_note']='Fixed window, small reference reused ONLY for diagnostic pilot test; no window selection.' if pilot is None else 'Independent supplied pilot.'
    return out


def holdout_gate(results,margin_log=.05,margin_area=.10):
    """One-sided noninferiority (not equivalence); every protocol and emulator unit.
    Same truth bootstrap. Missing/nonstationary units fail, never disappear.
    """
    reasons=[]
    def valid_ci(ci):
        try:
            a=np.asarray(ci,float)
            return a.shape==(2,) and np.isfinite(a).all() and a[0]<=a[1]
        except (TypeError,ValueError):return False
    if set(results)!=EXPECTED_PROTOCOLS:
        reasons.append('exact ten-protocol holdout set required')
    for name,r in results.items():
        pairs=r.get('paired_E_phi6_minus_emu',{})
        if set(pairs)!={'emu_s1','emu_s2','emu_s3'}:
            reasons.append(f'{name}: three comparator units required')
        for unit,p in pairs.items():
            if not valid_ci(p.get('ci95')) or p['ci95'][1]>margin_log:
                reasons.append(f'{name}/{unit}: E_m2 noninferiority not established')
        if name in ('hyst','hystslow'):
            a=r.get('paired_area_emu_minus_phi6',{})
            if set(a)!={'emu_s1','emu_s2','emu_s3'}:
                reasons.append(f'{name}: area units missing')
            for unit,p in a.items():
                ci=p.get('ci95')
                if not valid_ci(ci) or ci[0]<-margin_area:
                    reasons.append(f'{name}/{unit}: stationary area noninferiority unavailable/not established')
    return dict(passed=not reasons,reasons=reasons,margin_log=margin_log,margin_area=margin_area,
                interpretation='one-sided bounds; not equivalence, no L128 evidence')


def table(results):
    rows=['| protocol | method | E_m2 | signed loop-area r |','|---|---|---:|---:|']
    for key,r in results.items():
        for name,vals in r['summary'].items():
            area=r.get('cycles',{}).get('methods',{}).get(name,{}).get('rel_A_m')
            rows.append(f"| {key} | {name} | {vals['E_m2']['point']:.4g} | {'not available' if area is None else format(area,'.4g')} |")
    return '\n'.join(rows)+'\n'
