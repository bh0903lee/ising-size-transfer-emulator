"""Small-observation-only FSS baseline; never reads held-out large-system truth.

Models: U4=F(x)+qG(x), log(m2)=-2(beta/nu)log(L/Lref)+H(x)+qJ(x),
x=(T-Tc)/Twidth*(L/Lref)**(1/nu), q=(L/Lref)**(-omega).
Polynomial functions use profiled ridge regression in a Chebyshev basis scaled to
the fitted x support (degrees 3-6); GP functions use RBF covariances
K(x,x') + a^2*q*q'*K(x,x') with per-observable scales profiled by marginal
likelihood and length/correction amplitude a chosen on validation chains.
This is an implementable comparator, NOT a reproduction of Harada's complete
Bayesian method. Fitted Tc, nu, beta/nu are shared between observables; no
exact Ising exponents are used by default (oracle control is labelled).

Independent chain subsets choose hyperparameters, then all small chains refit.
The validation score cannot certify large-L extrapolation. Delta-method SEs and
GP posterior SDs omit parameter uncertainty, cross-observable covariance and
model discrepancy. Three sizes rarely identify correction exponents robustly:
omega in {none,.5,1,2} is an explicit candidate prior, not an inferred
universal exponent. Identifiability is flagged from a finite-difference Hessian
condition number and the spread of near-optimal multistart solutions.
No bootstrap or production experiment is performed by importing this module.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time

import numpy as np
import scipy
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares, minimize, minimize_scalar

ROOT=Path(__file__).resolve().parents[2]


def safe_output(path):
    path=Path(path).resolve()
    protected=[ROOT/name for name in ('ml_round2','probe_records','data','results','figures','logs','src','tests','docs')]
    protected += list(ROOT.glob('claude_*'))
    if any(path==old or old in path.parents for old in protected):
        raise ValueError('output must be outside protected original experiment directories')
    if path.exists():
        raise FileExistsError(f'refusing to overwrite {path}')
    return path


def load_small(path, relative_window=.08):
    """Read only fine/wide L<=24 moments from the actual tsm_*.npz schema.

    Scan arrays are allowed but never fitted. All lattice-tagged arrays are
    screened before reading, including unused fields; large-system files fail.
    Mixing gates are the supplied whole-chain diagnostics, not re-estimated
    from unavailable trajectories. No companion metadata or directory is read.
    """
    path = Path(path)
    if not path.name.startswith('tsm_') or not 0 < relative_window <= .25:
        raise ValueError('require tsm_*.npz small data and 0 < relative_window <= .25')
    groups = []
    with np.load(path, allow_pickle=False) as z:
        for key in z.files:
            sizes = re.findall(r'(?:^|_)L(\d+)(?:_|$)', key)
            if any(int(size) > 24 for size in sizes) or 'tlarge' in key or 'truth' in key:
                raise ValueError('only small calibration lattices L<=24 are allowed')
        if 'T_fine' not in z:
            raise ValueError('missing T_fine')
        fine = np.asarray(z['T_fine'], float)
        if fine.ndim != 1 or len(fine) < 4 or not np.isfinite(fine).all() or np.any(np.diff(fine)<=0) or fine.min()<=0:
            raise ValueError('invalid fine temperature grid')
        centre = float(np.median(fine))
        for key in sorted(z.files):
            match = re.fullmatch(r'(fine|wide)_L(\d+)_m2c', key)
            if not match:
                continue
            tag, size = match.group(1), int(match.group(2))
            prefix = f'{tag}_L{size}_'
            required = [f'T_{tag}', prefix+'m4c', prefix+'rhat_m2', prefix+'ess_m2']
            if any(k not in z for k in required):
                raise ValueError(f'missing required moments or mixing diagnostics for {prefix}')
            T, m2, m4 = np.asarray(z[f'T_{tag}'], float), np.asarray(z[key], float), np.asarray(z[prefix+'m4c'], float)
            rhat, ess = np.asarray(z[prefix+'rhat_m2'], float), np.asarray(z[prefix+'ess_m2'], float)
            if T.ndim != 1 or len(T)<4 or np.any(np.diff(T)<=0) or not np.isfinite(T).all():
                raise ValueError('invalid temperature grid')
            if m2.shape != m4.shape or m2.ndim != 2 or m2.shape[0]!=len(T) or m2.shape[1]<12:
                raise ValueError('moments require matching [temperature, >=12 independent chains] arrays')
            if not np.isfinite(m2).all() or not np.isfinite(m4).all() or np.any(m2<=0) or np.any(m2>1) or np.any(m4<0) or np.any(m4>1):
                raise ValueError('invalid or nonfinite bounded-spin moments')
            if np.any(m4<m2*m2-1e-7) or np.any(m4>m2+1e-7):
                raise ValueError('infeasible bounded-spin moments: require m2^2 <= m4 <= m2')
            if rhat.shape != T.shape or ess.shape != T.shape:
                raise ValueError('invalid mixing diagnostic shape')
            keep = np.isfinite(rhat) & np.isfinite(ess) & (rhat < 1.1) & (ess >= 100) & (abs(T/centre-1) <= relative_window)
            groups.append(dict(key=prefix, L=size, T=T[keep], m2=m2[keep], m4=m4[keep],
                               kept_temperature_indices=np.flatnonzero(keep).tolist(),
                               excluded_cells=int((~keep).sum()), input_cells=len(T),
                               tc_bounds=[float(fine.min()), float(fine.max())],
                               relative_window=relative_window))
    if not groups or any(len(g['T'])<3 for g in groups):
        raise ValueError('insufficient resolved small-data cells after mixing/window gates')
    if len(set(g['L'] for g in groups)) < 3:
        raise ValueError('at least three small lattice sizes are required')
    return groups


def split_chains(groups, seed=20261007, train_fraction=.7):
    if not .3 <= train_fraction <= .8:
        raise ValueError('train fraction must leave substantial independent validation chains')
    rng = np.random.default_rng(seed)
    train, valid, manifest = [], [], {}
    for group in groups:
        n = group['m2'].shape[1]
        # Production chains are equal cold+/cold-/hot thirds; retain all thirds.
        strata = np.array_split(np.arange(n), 3) if n%3==0 else [np.arange(n)]
        tr, va = [], []
        for stratum in strata:
            perm = rng.permutation(stratum)
            k = int(len(perm)*train_fraction)
            tr.extend(perm[:k].tolist()); va.extend(perm[k:].tolist())
        manifest[group['key']] = dict(train=sorted(tr), validation=sorted(va),
                                     stratification='initialization thirds' if n%3==0 else 'unstratified')
        for indices, output in ((tr,train),(va,valid)):
            output.append({**group, 'm2':group['m2'][:,indices], 'm4':group['m4'][:,indices]})
    return train, valid, manifest


def summarize(groups):
    T, L, y, se = [], [], [], []
    for group in groups:
        a,b = group['m2'], group['m4']
        n = a.shape[1]; A=a.mean(1); B=b.mean(1)
        # Influence functions retain within-chain m2/m4 covariance for Binder.
        iu = 2*B[:,None]*(a-A[:,None])/(3*A[:,None]**3)-(b-B[:,None])/(3*A[:,None]**2)
        im = (a-A[:,None])/A[:,None]
        yy = np.column_stack((1-B/(3*A*A), np.log(A)))
        ss = np.column_stack((iu.std(1,ddof=1), im.std(1,ddof=1)))/math.sqrt(n)
        T.extend(group['T']); L.extend([group['L']]*len(A)); y.extend(yy); se.extend(np.maximum(ss, 1e-5))
    return dict(T=np.array(T), L=np.array(L,float), y=np.array(y), se=np.array(se),
                tc_bounds=groups[0]['tc_bounds'])


PHYSICAL=('Tc','nu','beta_over_nu')
ISING_PRIOR=dict(nu=1.,beta_over_nu=.125)
GP_LOG_SCALE_BOUNDS=(-3.,3.)  # log multiplier on max(std(y),floor)
# Multistart design over (Tc fraction of the small fine window, nu, beta/nu): each
# level of each coordinate appears twice; beta/nu starts are not only Ising 1/8.
START_DESIGN=((.3,.75,.08),(.5,1.,.125),(.7,1.4,.2),(.3,1.4,.125),(.5,.75,.2),(.7,1.,.08))
NEAR_OPTIMAL_NLL=.5          # attempts within this NLL of the best count as equally good
SPREAD_TOLERANCE=.01         # parameter spread / bound width among near-optimal starts
CONDITION_LIMIT=1e8
GP_SCALE_CYCLES=6


def _basis(x, scale, degree):
    """Chebyshev basis on x/scale; scale is the max |x| of fitted rows, so supported x maps into [-1,1]."""
    return np.polynomial.chebyshev.chebvander(np.asarray(x,float)/scale, degree)


def _design(x, L, reference, candidate, scale=1.):
    base = _basis(x, scale, candidate.get('degree',2))
    if candidate.get('omega') is not None:
        # Correction uses at most linear x to limit confounding on three sizes.
        correction = np.column_stack((np.ones_like(x),np.asarray(x)/scale))*((L/reference)**(-candidate['omega']))[:,None]
        return np.column_stack((base,correction))
    return base


def _kernel(x, L, xp, Lp, reference, candidate, scale):
    K = scale**2*np.exp(-.5*((x[:,None]-xp[None,:])/candidate['length'])**2)
    if candidate.get('omega') is not None:
        q = (L/reference)**(-candidate['omega']); qp=(Lp/reference)**(-candidate['omega'])
        K *= 1+candidate['correction_amplitude']**2*q[:,None]*qp[None,:]
    return K


def _identifiability(objective, popt, lower, upper, names, attempts, best_value):
    """Curvature and multistart diagnostics in bound-scaled coordinates u=(p-lo)/(hi-lo).

    The Hessian is a central finite difference of the minimized NLL-like objective
    (poly: chi2/2, GP: negative log marginal likelihood). curvature_se is a Laplace
    approximation conditional on the model; it omits model discrepancy.
    """
    width=upper-lower; n=len(popt); out=dict(parameter_names=list(names),reasons=[])
    near=[a for a in attempts if a.get('success') and a.get('objective') is not None and a['objective']<=best_value+NEAR_OPTIMAL_NLL]
    spread={}
    for i,name in enumerate(names):
        values=[a['parameters'][i] for a in near]
        spread[name]=float((max(values)-min(values))/width[i]) if values else None
    out.update(n_attempts=len(attempts),n_near_optimal=len(near),near_optimal_nll=NEAR_OPTIMAL_NLL,
               multistart_spread_over_bound_width=spread)
    if any(v is not None and v>SPREAD_TOLERANCE for v in spread.values()):
        out['reasons'].append('near-optimal multistart solutions differ by more than 1% of a bound width')
    if n==0:
        out.update(hessian_condition=None,hessian_eigenvalues_scaled=[],curvature_se={},weak=bool(out['reasons']))
        return out
    h=1e-3; u0=np.clip((popt-lower)/width,2*h,1-2*h)
    f=lambda u: float(objective(lower+u*width))
    f0=f(u0); H=np.zeros((n,n)); E=np.eye(n)*h
    try:
        for i in range(n):
            H[i,i]=(f(u0+E[i])-2*f0+f(u0-E[i]))/h**2
            for j in range(i):
                H[i,j]=H[j,i]=(f(u0+E[i]+E[j])-f(u0+E[i]-E[j])-f(u0-E[i]+E[j])+f(u0-E[i]-E[j]))/(4*h*h)
        finite=bool(np.isfinite(H).all())
    except (ValueError,np.linalg.LinAlgError,FloatingPointError):
        finite=False
    if not finite:
        out['reasons'].append('nonfinite objective near optimum; curvature unavailable')
        out.update(hessian_condition=None,hessian_eigenvalues_scaled=[],curvature_se={},weak=True)
        return out
    eig=np.linalg.eigvalsh(H); top=float(max(abs(eig).max(),1e-300))
    condition=float(top/eig.min()) if eig.min()>0 else float('inf')
    if eig.min()<=1e-12*top:
        out['reasons'].append('Hessian not positive definite at optimum (flat or saddle direction)')
    elif condition>CONDITION_LIMIT:
        out['reasons'].append(f'Hessian condition number {condition:.3g} exceeds {CONDITION_LIMIT:.0e}')
    se={}
    if eig.min()>0:
        cov=np.linalg.inv(H)
        se={name:float(math.sqrt(max(cov[i,i],0))*width[i]) for i,name in enumerate(names)}
    out.update(hessian_condition=condition if math.isfinite(condition) else None,
               hessian_eigenvalues_scaled=eig.tolist(),curvature_se=se,
               curvature_se_scope='Laplace curvature of the fit objective; conditional on model, omits model discrepancy and noise-model misfit',
               weak=bool(out['reasons']))
    return out


def fit_model(rows, candidate, fixed_exponents=False, max_nfev=800, fixed_parameters=None):
    """Fit a candidate using ONLY its supplied small rows; report failures.

    Bounds nu=[.5,2], beta/nu=[.05,.5], Tc inside observed fine grid are explicit
    modeling priors. Fixed exponents nu=1,beta/nu=.125 are oracle/prior control.
    fixed_parameters (any of Tc/nu/beta_over_nu) are copied, not fitted; with nu
    and beta/nu fixed two sizes are allowed (used only by the weak size diagnostic).
    GP per-observable scale multipliers are profiled by marginal likelihood;
    length and correction amplitude are candidate hyperparameters chosen on
    validation chains.
    """
    T,L,y,se = (np.asarray(rows[k],float) for k in ('T','L','y','se'))
    if T.ndim!=1 or L.shape!=T.shape or y.shape!=(len(T),2) or se.shape!=y.shape or not all(np.isfinite(a).all() for a in (T,L,y,se)) or np.any(se<=0):
        raise ValueError('invalid FSS rows')
    fixed=dict(ISING_PRIOR) if fixed_exponents else {}
    for name,value in (fixed_parameters or {}).items():
        if name not in PHYSICAL or not math.isfinite(float(value)):
            raise ValueError('invalid fixed parameter')
        fixed[name]=float(value)
    need=2 if {'nu','beta_over_nu'}<=set(fixed) else 3
    if len(np.unique(L))<need or np.any(L>24) or np.any(L<=0) or len(T)<12:
        raise ValueError(f'need >={need} small sizes L<=24 and >=12 rows')
    kind=candidate.get('kind')
    if kind not in ('poly','gp') or candidate.get('omega') is not None and not .5<=candidate['omega']<=3:
        raise ValueError('invalid method or correction exponent prior')
    if kind=='poly' and (candidate.get('degree',2) not in range(1,9) or candidate.get('ridge',0)<0):
        raise ValueError('invalid polynomial settings')
    if kind=='gp' and (candidate.get('length',0)<=0 or (candidate.get('omega') is not None and not candidate.get('correction_amplitude',-1)>=0)):
        raise ValueError('invalid GP hyperparameters')
    reference=float(L.max()); tlo,thi=map(float,rows['tc_bounds']); width=thi-tlo
    if not 0<tlo<thi:
        raise ValueError('invalid Tc bounds')
    all_bounds=dict(Tc=(tlo,thi),nu=(.5,2.),beta_over_nu=(.05,.5))
    names=[n for n in PHYSICAL if n not in fixed]
    bounds=[all_bounds[n] for n in names]
    lower=np.array([b[0] for b in bounds]); upper=np.array([b[1] for b in bounds])
    gp_base_scales=np.maximum(y.std(0), [.05,.1])

    def parameters(p):
        out=dict(fixed); out.update(zip(names,map(float,p)))
        return out

    def scaled_x(par):
        return (T-par['Tc'])/width*(L/reference)**(1/par['nu'])

    def evaluate(p, log_scales=None):
        par=parameters(p); x=scaled_x(par)
        target=y.copy(); target[:,1]+=2*par['beta_over_nu']*np.log(L/reference)
        if kind=='poly':
            scale=float(max(np.abs(x).max(),1e-12))
            design=_design(x,L,reference,candidate,scale); coefs=[]; res=[]; data_res=[]
            ridge=float(candidate.get('ridge',1e-8))
            for j in range(2):
                mat=design/se[:,j,None]; val=target[:,j]/se[:,j]
                reg=np.sqrt(ridge)*np.eye(mat.shape[1]); reg[0,0]=0
                coef=np.linalg.lstsq(np.vstack((mat,reg)),np.r_[val,np.zeros(len(reg))],rcond=None)[0]
                coefs.append(coef.tolist()); data_res.extend((mat@coef-val).tolist()); res.extend((mat@coef-val).tolist()); res.extend((reg@coef).tolist())
            chi2=float(np.sum(np.square(data_res)))
            return np.array(res),dict(coefficients=coefs,basis_scale=scale,basis='chebyshev(x/basis_scale)',chi2=chi2,
                                      n_data_residuals=len(data_res),n_linear_coefficients=2*design.shape[1])
        # Each observable's GP scale enters only its own NLL term, so it is profiled
        # exactly by a bounded 1-D maximisation of the marginal likelihood.
        def term(j, log_scale):
            scale=float(gp_base_scales[j]*math.exp(log_scale))
            K=_kernel(x,L,x,L,reference,candidate,scale)
            K[np.diag_indices_from(K)]+=se[:,j]**2+1e-10
            fact=cho_factor(K,lower=True,check_finite=False)
            ones=np.ones(len(T)); invone=cho_solve(fact,ones,check_finite=False)
            const=float(invone@target[:,j]/(invone@ones))
            residual=target[:,j]-const; alpha=cho_solve(fact,residual,check_finite=False)
            nll=float(.5*residual@alpha+np.log(np.diag(fact[0])).sum()+.5*len(T)*np.log(2*np.pi))
            return nll,alpha,const,scale
        nll=0.; alphas=[]; constants=[]; scales=[]; profiled=[]
        for j in range(2):
            if log_scales is None:
                ls=float(minimize_scalar(lambda v:term(j,v)[0],bounds=GP_LOG_SCALE_BOUNDS,method='bounded',options={'xatol':1e-9}).x)
            else:
                ls=float(log_scales[j])
            value,alpha,const,scale=term(j,ls)
            nll+=value; alphas.append(alpha.tolist()); constants.append(const); scales.append(scale); profiled.append(ls)
        return float(nll),dict(x=x.tolist(),L=L.tolist(),se=se.tolist(),
                               scales=scales,log_scale_multipliers=profiled,constants=constants,alphas=alphas)

    def objective(p):
        value,_=evaluate(p)
        return .5*float(np.sum(np.square(value))) if kind=='poly' else float(value)

    starts=[]
    for tf,nu0,b0 in START_DESIGN:
        full=dict(Tc=tlo+tf*width,nu=nu0,beta_over_nu=b0)
        start=[full[n] for n in names]
        if start not in starts:
            starts.append(start)
    attempts=[]; best=None
    if not names:
        value=objective(np.array([]))
        attempts.append(dict(start=[],success=True,objective=value,message='no free parameters',nfev=1,parameters=[]))
        best=(value,np.array([]))
    for start in (starts if names else []):
        start=np.array(start,float)
        try:
            if kind=='poly':
                opt=least_squares(lambda p:evaluate(p)[0],start,bounds=(lower,upper),
                                  max_nfev=max_nfev,xtol=1e-9,ftol=1e-9,gtol=1e-8,x_scale='jac')
                value=.5*float(np.sum(opt.fun**2))
            else:
                # Block-coordinate ascent of the marginal likelihood: profile the two
                # GP scales exactly, optimise Tc/exponents with scales held fixed, repeat.
                current=start; ls=evaluate(current)[1]['log_scale_multipliers']; nfev=0; cycles=0
                for cycles in range(1,GP_SCALE_CYCLES+1):
                    opt=minimize(lambda p:evaluate(p,ls)[0],current,method='L-BFGS-B',bounds=bounds,
                                 options={'maxiter':max_nfev,'ftol':1e-12,'maxls':40})
                    nfev+=int(opt.nfev); current=opt.x
                    new=evaluate(current)[1]['log_scale_multipliers']
                    moved=max(abs(a-b) for a,b in zip(new,ls)); ls=new
                    if moved<1e-3:
                        break
                value=objective(current)
                opt.x=current; opt.nfev=nfev
                opt.message=f'{opt.message}; scale cycles={cycles}, last log-scale move={moved:.2g}'
            attempts.append(dict(start=start.tolist(),success=bool(opt.success),objective=value if np.isfinite(value) else None,
                                 message=str(opt.message),nfev=int(opt.nfev),parameters=np.asarray(opt.x).tolist()))
            if opt.success and np.isfinite(value) and (best is None or value<best[0]):
                best=(value,opt.x)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            attempts.append(dict(start=start.tolist(),success=False,error=str(exc)))
    if best is None:
        return dict(status='failed',candidate=candidate,diagnostics=dict(attempts=attempts,parameter_names=names))
    value,popt=best; par=parameters(popt)
    _,state=evaluate(popt)
    x=scaled_x(par)
    hits=[name for name,p,(lo,hi) in zip(names,popt,bounds) if min(p-lo,hi-p)/(hi-lo)<.005]
    ident=_identifiability(objective,np.asarray(popt,float),lower,upper,names,attempts,value)
    fit_quality={}
    if kind=='poly':
        dof=state['n_data_residuals']-state['n_linear_coefficients']-len(names)
        fit_quality=dict(chi2=state['chi2'],dof=dof,reduced_chi2=state['chi2']/dof if dof>0 else None,
                         scope='chain-mean SE only; temperature/observable covariance ignored')
    else:
        fit_quality=dict(chi2=None,dof=None,reduced_chi2=None,scope='GP interpolates; residual chi2 not a goodness-of-fit measure')
    physical={k:float(par[k]) for k in PHYSICAL}
    fitted_hyper=dict(zip(('log_scale_U','log_scale_logm2'),state['log_scale_multipliers'])) if kind=='gp' else {}
    hits+=[name for name,v in fitted_hyper.items() if min(v-GP_LOG_SCALE_BOUNDS[0],GP_LOG_SCALE_BOUNDS[1]-v)<.03]
    return dict(status='ok',candidate=candidate,parameters=physical,fitted_gp_log_scale_multipliers=fitted_hyper,
                exponent_access=('fixed Ising oracle/prior' if fixed_exponents else
                                 ('copied from another fit (weak diagnostic only)' if fixed_parameters else 'estimated from small observations')),
                fixed_parameters=fixed,
                bounds=dict(zip(names,[list(b) for b in bounds])),reference_L=reference,Twidth=width,
                x_support=[float(x.min()),float(x.max())],minimum_L=float(L.min()),fit_sizes=sorted(set(map(int,L))),state=state,
                fit_quality=fit_quality,
                diagnostics=dict(objective=value,attempts=attempts,parameter_names=names,boundary_hits=hits,
                    weak_identifiability=ident['weak'],identifiability=ident,
                    warning='Only three size levels may confound Tc, exponents and correction amplitudes; curvature/multistart checks are local, not a certificate.'))


def predict(model, sizes, temperatures, max_size=128):
    if len(sizes)!=len(temperatures) or max_size<1:
        raise ValueError('predictions require paired sizes/temperatures and positive size ceiling')
    if model['status']!='ok':
        return [dict(L=float(L),T=float(T),status='abstain',reason='fit failed') for L,T in zip(sizes,temperatures)]
    p=model['parameters']; c=model['candidate']; state=model['state']; reference=model['reference_L']
    output=[]
    gp_cache={}
    for size,temp in zip(sizes,temperatures):
        size,temp=float(size),float(temp)
        if not math.isfinite(size) or not math.isfinite(temp) or size<=0 or temp<=0:
            raise ValueError('finite positive size and temperature required')
        row=dict(L=size,T=temp)
        x=(temp-p['Tc'])/model['Twidth']*(size/reference)**(1/p['nu'])
        if size<model['minimum_L'] or size>max_size or not model['x_support'][0]-1e-10<=x<=model['x_support'][1]+1e-10:
            output.append({**row,'status':'abstain','reason':'outside size ceiling or observed scaled-coordinate support','x':x}); continue
        if c['kind']=='poly':
            design=_design(np.array([x]),np.array([size]),reference,c,state['basis_scale'])
            values=np.array([float((design@coef)[0]) for coef in np.array(state['coefficients'])])
            extra=dict(uncertainty_scope='none; polynomial point prediction only')
        else:
            xx=np.array(state['x']); LL=np.array(state['L']); values=[]; variance=[]
            for j in range(2):
                if j not in gp_cache:
                    K=_kernel(xx,LL,xx,LL,reference,c,state['scales'][j])
                    K[np.diag_indices_from(K)]+=np.array(state['se'])[:,j]**2+1e-10
                    gp_cache[j]=cho_factor(K,lower=True)
                k=_kernel(np.array([x]),np.array([size]),xx,LL,reference,c,state['scales'][j])[0]
                values.append(state['constants'][j]+k@np.array(state['alphas'][j]))
                kxx=_kernel(np.array([x]),np.array([size]),np.array([x]),np.array([size]),reference,c,state['scales'][j])[0,0]
                variance.append(max(0,float(kxx-k@cho_solve(gp_cache[j],k))))
            values=np.array(values)
            extra=dict(conditional_sd=np.sqrt(variance).tolist(),uncertainty_scope='conditional GP function only; excludes fitted-parameter and model-discrepancy uncertainty')
        values[1]-=2*p['beta_over_nu']*np.log(size/reference)
        if not np.isfinite(values).all() or values[0]>2/3+1e-8 or values[1]>1e-8:
            output.append({**row,'status':'abstain','reason':'nonphysical or nonfinite predicted moment'}); continue
        # For |m|<=1, m2^2<=m4<=m2. Lower bound follows from U4<=2/3;
        # test upper bound in log space to avoid exp underflow/overflow.
        if math.log(3)+math.log1p(-values[0])+values[1]>1e-7:
            output.append({**row,'status':'abstain','reason':'infeasible bounded moments: implied m4 exceeds m2'}); continue
        output.append({**row,'status':'ok','U4':float(values[0]),'logm2':float(values[1]),'x':x,
                       'size_extrapolation':bool(size>reference),**extra})
    return output


POLY_DEGREES=(3,4,5,6)
OMEGAS=(None,.5,1.,2.)
GP_LENGTHS=(.5,1.)
GP_CORRECTION_AMPLITUDES=(.1,.3,1.)


def default_candidates(method='all'):
    out=[]
    if method in ('all','poly'):
        out += [dict(kind='poly',degree=d,omega=o,ridge=1e-8) for d in POLY_DEGREES for o in OMEGAS]
    if method in ('all','gp'):
        for ell in GP_LENGTHS:
            for o in OMEGAS:
                amps=[None] if o is None else GP_CORRECTION_AMPLITUDES
                out += [dict(kind='gp',length=ell,omega=o,correction_amplitude=a) for a in amps]
    return out


def family_name(candidate):
    return candidate['kind']+('_no_correction' if candidate.get('omega') is None else '_correction')


def size_extrapolation_diagnostic(groups, model, max_size=24):
    """WEAK small-only diagnostic: refit the same candidate on sizes < max L with
    Tc, nu, beta/nu COPIED from the all-size fit (which saw the largest small size),
    then predict the largest small size. Not an independent holdout; never used
    for selection."""
    label=('weak diagnostic: Tc/nu/beta_over_nu copied from the 3-size fit that used L_max; '
           'only scaling functions are refit without L_max; not independent size validation; not used for selection')
    if model.get('status')!='ok':
        return dict(status='skipped',reason='model not fitted',label=label,used_for_selection=False)
    rows=summarize(groups); top=float(rows['L'].max())
    keep=rows['L']<top
    sub={k:(v[keep] if isinstance(v,np.ndarray) else v) for k,v in rows.items()}
    try:
        fixed={k:model['parameters'][k] for k in PHYSICAL}
        fm=fit_model(sub,model['candidate'],fixed_parameters=fixed)
    except ValueError as exc:
        return dict(status='failed',reason=str(exc),label=label,used_for_selection=False)
    held=~keep
    preds=predict(fm,rows['L'][held],rows['T'][held],max_size=max_size)
    du=[];dm=[];n_abstain=0
    for p,obs in zip(preds,rows['y'][held]):
        if p['status']!='ok':
            n_abstain+=1; continue
        du.append(abs(p['U4']-obs[0])); dm.append(abs(math.expm1(p['logm2']-obs[1])))
    return dict(status=fm['status'],label=label,used_for_selection=False,fit_sizes=fm.get('fit_sizes'),
                held_out_size=int(top),n_planned=len(preds),n_scored=len(du),n_abstain=n_abstain,
                mean_abs_U4=float(np.mean(du)) if du else None,mean_relative_m2=float(np.mean(dm)) if dm else None,
                copied_parameters=fixed)


def _sha(path):
    digest=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def prediction_temperatures(input_path,reference_path,offsets):
    """Read Tref from a same-target SMALL metadata file, never from truth."""
    source,reference=Path(input_path).resolve(),Path(reference_path).resolve()
    if not source.name.startswith('tsm_') or reference.name!=source.with_suffix('.json').name:
        raise ValueError('temperature-reference must be tsm_SAME_TARGET.json')
    digest=_sha(reference)
    with reference.open() as f:
        metadata=json.load(f)
    target=source.stem.removeprefix('tsm_')
    if metadata.get('target')!=target:
        raise ValueError('temperature-reference target differs from calibration target')
    tref=metadata.get('Tref')
    if not isinstance(tref,(int,float)) or not math.isfinite(tref) or tref<=0 or not offsets or not all(math.isfinite(x) and 1+x>0 for x in offsets):
        raise ValueError('invalid small Tref or offsets')
    if _sha(reference)!=digest:
        raise RuntimeError('small temperature-reference changed during read')
    temperatures=[float(tref*(1+x)) for x in offsets]
    return temperatures,dict(path=str(reference),sha256=digest,target=target,Tref=tref,offsets=offsets,
                             scope='prediction coordinates only; not supplied to fitter or candidate selection')


# Main/tc evaluation protocol (shared/main/config_main.json, shared/tc/config_tc.json):
# sizes below LARGE_FROM were scored on 5 offsets, sizes >= LARGE_FROM on 3.
MAIN_LARGE_FROM=128
MAIN_SMALL_OFFSET_COUNT=5


def offset_warnings(sizes, temperatures_per_size):
    """Warn when L<128 requests use fewer temperatures than main's 5-offset grid."""
    out=[]
    short=sorted({int(L) for L in sizes if int(L)<MAIN_LARGE_FROM})
    if short and temperatures_per_size<MAIN_SMALL_OFFSET_COUNT:
        out.append(f'WARNING: sizes {short} (< {MAIN_LARGE_FROM}) requested at {temperatures_per_size} temperatures; '
                   f'main/tc FSS_est used {MAIN_SMALL_OFFSET_COUNT} offsets there, so per-L means are not directly comparable')
    return out


def run(input_path, output_path, sizes, temperatures, candidates=None, seed=20261007,
        fixed_exponents=False, max_size=128, relative_window=.08,temperature_reference=None,warnings=None):
    """Select on held-out small chains, refit, and write one exclusive JSON.

    No large-truth argument exists. Requested prediction T/L never enter fit or
    candidate selection. Candidate scores normalize residuals by train+validation
    chain-mean sampling variance; they are not calibrated predictive likelihoods.
    Every candidate is also refit on all small data and its predictions stored
    (candidate_predictions) for descriptive sensitivity only.
    """
    output_path=safe_output(output_path)
    if len(sizes)!=len(temperatures) or not sizes or any(not math.isfinite(float(L)) or float(L)<=0 or int(L)!=L for L in sizes) or any(not math.isfinite(float(T)) or T<=0 for T in temperatures):
        raise ValueError('nonempty paired positive integer sizes and physical temperatures required')
    started=time.monotonic(); source=Path(input_path).resolve(); before=_sha(source)
    groups=load_small(source,relative_window)
    train,validation,split=split_chains(groups,seed)
    tr,va=summarize(train),summarize(validation)
    full=summarize(groups)
    candidates=candidates if candidates is not None else default_candidates()
    scores=[]
    for candidate in candidates:
        model=fit_model(tr,candidate,fixed_exponents)
        predictions=predict(model,va['L'],va['T'],max_size=24)
        complete=all(p['status']=='ok' for p in predictions)
        score=None
        if complete:
            yp=np.array([[p['U4'],p['logm2']] for p in predictions])
            score=float(np.mean((yp-va['y'])**2/(tr['se']**2+va['se']**2)))
        scores.append(dict(candidate=candidate,family=family_name(candidate),validation_score=score,
                           complete_validation=complete,fit_quality=model.get('fit_quality'),
                           fit_diagnostics=model['diagnostics']))
    eligible=[i for i,s in enumerate(scores) if s['validation_score'] is not None and math.isfinite(s['validation_score'])]
    unfitted_predictions=[dict(L=float(L),T=float(T),status='abstain',reason='no eligible fitted candidate') for L,T in zip(sizes,temperatures)]
    # All-small refit of every candidate (selection already fixed by validation scores above).
    refits=[fit_model(full,c,fixed_exponents) for c in candidates]
    candidate_predictions=[]
    for i,(c,fm) in enumerate(zip(candidates,refits)):
        candidate_predictions.append(dict(index=i,candidate=c,family=family_name(c),status=fm['status'],
            validation_score=scores[i]['validation_score'],parameters=fm.get('parameters'),
            fitted_gp_log_scale_multipliers=fm.get('fitted_gp_log_scale_multipliers'),fit_quality=fm.get('fit_quality'),
            weak_identifiability=fm['diagnostics'].get('weak_identifiability'),
            identifiability_reasons=fm['diagnostics'].get('identifiability',{}).get('reasons'),
            predictions=predict(fm,sizes,temperatures,max_size),
            scope='descriptive sensitivity only; not selected unless index equals selected_candidate'))
    family_comparisons={}
    for family in sorted(set(s['family'] for s in scores)):
        members=[i for i in eligible if scores[i]['family']==family]
        if not members:
            family_comparisons[family]=dict(status='failed',reason='no eligible validation fit',predictions=unfitted_predictions)
            continue
        chosen=min(members,key=lambda i:scores[i]['validation_score'])
        fm=refits[chosen]
        family_comparisons[family]=dict(status=fm['status'],selected_candidate=chosen,model=fm,
                                       predictions=predict(fm,sizes,temperatures,max_size),
                                       size_extrapolation_diagnostic=size_extrapolation_diagnostic(groups,fm))
    if eligible:
        winner=min(eligible,key=lambda i:scores[i]['validation_score'])
        model=refits[winner]
        preds=predict(model,sizes,temperatures,max_size)
        result=dict(status=model['status'],selected_candidate=winner,model=model,predictions=preds,
                    size_extrapolation_diagnostic=size_extrapolation_diagnostic(groups,model))
    else:
        result=dict(status='failed',reason='no converged candidate with complete small-chain validation',predictions=unfitted_predictions)
    after=_sha(source)
    if before!=after:
        raise RuntimeError('input changed during fit; no result written')
    if temperature_reference is not None and (_sha(temperature_reference['path'])!=temperature_reference['sha256'] or temperature_reference['target']!=source.stem.removeprefix('tsm_')):
        raise RuntimeError('temperature-reference changed or target differs; no result written')
    result.update(schema='p3_small_only_fss_v1',target=source.stem.removeprefix('tsm_'),candidate_scores=scores,chain_split=split,
                  family_comparisons=family_comparisons,candidate_predictions=candidate_predictions,
                  input_gates=[dict(key=g['key'],excluded=g['excluded_cells'],input_cells=g['input_cells'],
                                    kept_temperature_indices=g['kept_temperature_indices']) for g in groups],
                  warnings=list(warnings or []),
                  protocol=dict(seed=seed,max_calibration_L=24,relative_window=relative_window,
                      Tc_bounds='observed fine temperature endpoints',nu_bounds=[.5,2.],beta_over_nu_bounds=[.05,.5],
                      multistart_design=[dict(Tc_fraction=a,nu=b,beta_over_nu=c) for a,b,c in START_DESIGN],
                      poly=dict(degrees=list(POLY_DEGREES),basis='Chebyshev in x/max|x_fit|',ridge=1e-8),
                      gp=dict(lengths=list(GP_LENGTHS),correction_amplitudes=list(GP_CORRECTION_AMPLITUDES),
                              scale='per-observable multiplier fitted by marginal likelihood',
                              selection='length and correction amplitude chosen on validation chains'),
                      omega_candidates=[o for o in OMEGAS],
                      identifiability=dict(hessian_condition_limit=CONDITION_LIMIT,near_optimal_nll=NEAR_OPTIMAL_NLL,
                                           multistart_spread_tolerance=SPREAD_TOLERANCE),
                      fixed_exponents=fixed_exponents,max_prediction_L=max_size,
                      selection='independent small-chain validation; all-small refit',
                      support='union of observed fitted scaling coordinates; extrapolation in L remains an assumption'),
                  provenance=dict(inputs=[str(source)],sha256={str(source):before},code_sha256=_sha(__file__),
                                  numpy_version=np.__version__,scipy_version=scipy.__version__,
                                  python_version=sys.version,interpreter=sys.executable,
                                  temperature_reference=temperature_reference,
                                  elapsed_seconds=time.monotonic()-started),
                  limitations=['No large-truth outcomes used; no causal guarantee of extrapolation.',
                    'Whole-input mixing diagnostics are trusted; subset trajectory mixing cannot be recomputed.',
                    'Delta-method chain SE assumes independent chains; temperature/observable covariance is not in fit.',
                    'Hyperparameter validation at small sizes (same T,L cells, independent chains) cannot validate correction form at larger sizes.',
                    'size_extrapolation_diagnostic copies Tc/exponents from a fit that used the held-out size; it is weak and informational.',
                    'No bootstrap, parameter confidence interval, or predictive coverage guarantee.'])
    # Exclusive mode protects races and existing artifacts; never overwrite.
    with output_path.open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input',required=True,help='single tsm_TARGET.npz small-chain summaries')
    parser.add_argument('--output',required=True,help='NEW frozen JSON path; overwrite refused')
    temperature_group=parser.add_mutually_exclusive_group(required=True)
    temperature_group.add_argument('--temperatures',type=float,nargs='+',help='prediction temperatures specified before viewing large truth')
    temperature_group.add_argument('--temperature-reference',help='same-target tsm_TARGET.json; use its SMALL-only Tref')
    parser.add_argument('--offsets',type=float,nargs='+',default=None,help='with --temperature-reference, Tref*(1+x); default -.01 0 .01 (main used 5 offsets -.02..+.02 for L<128)')
    parser.add_argument('--sizes',type=int,nargs='+',default=[32,64,128],help='crossed with requested temperatures')
    parser.add_argument('--method',choices=['all','poly','gp'],default='all')
    parser.add_argument('--seed',type=int,default=20261007)
    parser.add_argument('--fixed-ising-exponents',action='store_true',help='oracle/prior control nu=1,beta/nu=1/8')
    parser.add_argument('--max-prediction-size',type=int,default=128)
    parser.add_argument('--relative-window',type=float,default=.08,help='fixed small-temperature window around median T_fine')
    args=parser.parse_args(argv)
    metadata=None
    if args.temperature_reference:
        temperatures,metadata=prediction_temperatures(args.input,args.temperature_reference,args.offsets if args.offsets is not None else [-.01,0.,.01])
    else:
        if args.offsets is not None:
            parser.error('--offsets requires --temperature-reference')
        temperatures=args.temperatures
    warnings=offset_warnings(args.sizes,len(temperatures))
    for w in warnings:
        print(w,file=sys.stderr)
    pairs=[(L,T) for L in args.sizes for T in temperatures]
    result=run(args.input,args.output,[v[0] for v in pairs],[v[1] for v in pairs],
               default_candidates(args.method),args.seed,args.fixed_ising_exponents,
               args.max_prediction_size,args.relative_window,metadata,warnings)
    print(json.dumps(dict(status=result['status'],output=str(Path(args.output).resolve()))))
    return 0 if result['status']=='ok' else 2


if __name__=='__main__':
    raise SystemExit(main())
