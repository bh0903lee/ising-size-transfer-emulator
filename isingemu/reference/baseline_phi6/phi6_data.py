"""Small-system input loading. Every opened datum is hash-bound and size checked."""
import json
from pathlib import Path
import numpy as np
import torch
from phi6_guard import sha
from phi6_deps import tau_int, split_rhat


def moments(m, ec, q2=None):
    m=np.asarray(m,float); ec=np.asarray(ec,float)
    m2=m*m; a=m2.mean()
    if not np.isfinite(a) or a <= 0:
        raise ValueError('nonpositive m2; no artificial logarithm floor')
    return dict(lm2=float(np.log(a)), U4=float(1-(m2*m2).mean()/(3*a*a)), ec=float(ec.mean()),
                q2=float(np.mean(q2)) if q2 is not None else None)


def frame_stats(fr):
    y=(fr.float()-2)/2
    m=y.mean((-2,-1)).double().numpy()
    ec=-(y*(y.roll(1,-1)+y.roll(1,-2))).mean((-2,-1)).double().numpy()
    q2=(y*y).mean((-2,-1)).double().numpy()
    return m,ec,q2


def load_contract(path, sizes, frame_cap=None):
    if not sizes or not set(sizes) <= {8,16,24}:
        raise ValueError('reference contract restricted to L=8,16,24')
    path=Path(path); meta=json.loads((path/'contract.json').read_text())
    result=dict(eq=[],quench=[],inputs={str(path/'contract.json'):sha(path/'contract.json')})
    for L in sizes:
        for tag in ('eq_wide','eq_fine','quench'):
            p=path/f'{tag}_L{L}.pt'
            digest=sha(p)
            if meta['files'].get(p.name) != digest:
                raise RuntimeError(f'contract checksum mismatch {p.name}')
            result['inputs'][str(p)]=digest
            d=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
            if d['L'] != L or d['frames'].shape[-2:] != (L//2,L//2) or d['frame_sweeps'] != 2:
                raise ValueError('contract identity/physical time mismatch')
            cc=meta['cfg'];isq=tag=='quench'
            expected_grid=[cc['quench']['Tq']] if isq else (cc['T_wide'] if tag=='eq_wide' else meta['T_fine'])
            expected_chains=cc['quench']['chains'] if isq else cc['chains']
            expected_frames=cc['quench']['t_max']//2+1 if isq else cc['nframes'][str(L)]
            if d['kind']!=('quench' if isq else 'equilibrium') or d['J2']!=cc['J2'] or d['chains']!=expected_chains:
                raise ValueError('contract population/identity mismatch')
            if list(d['grid'])!=list(expected_grid) or tuple(d['frames'].shape)!=(expected_frames,len(expected_grid)*expected_chains,L//2,L//2) or d['frames'].dtype!=torch.int8:
                raise ValueError('contract grid/frames mismatch')
            if not np.allclose(d['T'].numpy(),np.repeat(expected_grid,expected_chains),rtol=0,atol=2e-7):
                raise ValueError('contract temperature axis mismatch')
            if isq and not np.array_equal(d['t_sweeps'],2*np.arange(expected_frames)):
                raise ValueError('quench time axis mismatch')
            B=int(d['chains']); nf=d['frames'].shape[0]
            if frame_cap is not None:
                nf=min(nf,frame_cap)
            for j,T in enumerate(d['grid']):
                # per-cell slicing avoids materializing the entire large fine-grid file.
                fr=d['frames'][:nf,j*B:(j+1)*B]
                m,ec,q2=frame_stats(fr)
                ident=dict(L=L,T=float(T),tag=tag)
                if tag=='quench':
                    result['quench'].append(dict(ident,m=m,ec=ec,initial=((fr[0].float()-2)/2).numpy()))
                else:
                    tau,closed=tau_int(m*m)
                    result['eq'].append(dict(ident,**moments(m,ec,q2),tau=float(tau),closed=bool(closed),
                                             rhat=float(split_rhat(m*m)),nframes=nf,chains=B))
    return result


def load_drive(path, L, protocol, schedule):
    if L not in (8,16,24) or Path(path).name != f"small_{protocol['name']}_L{L}.npz":
        raise ValueError('only named tier-B small-system trajectories may be loaded')
    with np.load(path,allow_pickle=False) as f:
        d={k:f[k] for k in ('t','T','m','ec')}
    Tk,rec,t=schedule(protocol)
    if not np.array_equal(d['t'],t) or not np.allclose(d['T'],Tk[rec],rtol=0,atol=1e-7):
        raise ValueError('tier-B schedule mismatch')
    if d['t'].ndim != 1 or d['T'].shape != d['t'].shape or d['m'].ndim != 2 or d['m'].shape[0]!=len(d['t']) or d['m'].shape != d['ec'].shape or d['m'].shape[1] < 6 or d['m'].shape[1]%3:
        raise ValueError('invalid tier-B chain layout')
    if not all(np.isfinite(v).all() for v in d.values()):
        raise ValueError('nonfinite tier-B reference')
    return d
