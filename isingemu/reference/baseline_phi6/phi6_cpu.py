"""Float64, single-thread native phi6 MALA. No automatic compile or simulation.

Build is a separate step, e.g. g++ -std=c++17 -O3 -fPIC -shared cpp_phi6.cpp
-o $ISEMU_WORK/phi6/libphi6.so (do not use -ffast-math); the default library path is
$PHI6_LIB or $ISEMU_WORK/phi6/libphi6.so. The caller must hash both source
and binary before use. This module loads only the named local binary.
RNG: mt19937_64, open-interval uniform, Box-Muller normals; same transition LAW
as phi6_model, deliberately not bitwise identical to Torch's RNG. Initial states
are supplied by the caller. Native stream is bound to contract_seed plus the
caller's torch generator initial_seed in the b3cpu-v1 namespace.
"""
import ctypes as C
import hashlib
import math
import os
from pathlib import Path
import numpy as np
import torch
import isingemu

STATIC=('a0','a1','a2','b','c6','kappa')
KINETIC=('gamma0','g1')
DEFAULT=dict(a0=-1.,a1=-2.,a2=0.,b=1.,c6=.5,kappa=.8,gamma0=.08,g1=0.)
HERE=Path(__file__).resolve().parent
_DP=C.POINTER(C.c_double)
_U64P=C.POINTER(C.c_uint64)
_BACKENDS={}


def _pointer(a):
    return a.ctypes.data_as(_DP)


def _array(a,shape=None,copy=False):
    a=np.array(a,dtype=np.float64,order='C',copy=True) if copy else np.ascontiguousarray(a,dtype=np.float64)
    if shape is not None and a.shape!=shape:
        raise ValueError(f'array shape {a.shape} != {shape}')
    if not np.isfinite(a).all():
        raise ValueError('nonfinite native input')
    return a


def _geometry(x):
    if x.ndim!=3 or x.shape[1]!=x.shape[2] or x.shape[0]<1 or x.shape[1]<4 or x.shape[1]%2:
        raise ValueError('state must be [B,even n>=4,n]')
    if max(x.shape)>2**31-1:
        raise ValueError('native int geometry overflow')
    return x.shape[0],x.shape[1]


def _parameters(theta):
    p=_array([theta[k] for k in STATIC+KINETIC],(8,))
    if p[4]<=0 or p[5]<=0 or p[6]<=0:
        raise ValueError('c6,kappa,gamma0 must be positive')
    return p


class _Backend:
    def __init__(self,path):
        self.path=Path(path).resolve()
        if not self.path.is_file():
            raise FileNotFoundError(f'compile the native library first: {self.path}')
        self.binary_sha256=hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.lib=C.CDLL(str(self.path))
        lib=self.lib;err=[C.c_char_p,C.c_size_t]
        lib.phi6_backend_version.argtypes=[];lib.phi6_backend_version.restype=C.c_char_p
        lib.phi6_create.argtypes=[C.c_uint64]+err;lib.phi6_create.restype=C.c_void_p
        lib.phi6_destroy.argtypes=[C.c_void_p];lib.phi6_destroy.restype=None
        lib.phi6_energy_force.argtypes=[_DP,C.c_int,C.c_int,_DP,_DP,C.c_double,C.c_int,_DP,_DP]+err
        lib.phi6_energy_force.restype=C.c_int
        lib.phi6_sweep_given.argtypes=[_DP,C.c_int,C.c_int]+[_DP]*7+[_U64P,_U64P]+err
        lib.phi6_sweep_given.restype=C.c_int
        lib.phi6_advance.argtypes=[C.c_void_p,_DP,C.c_int,C.c_int,_DP,_DP,C.c_double,C.c_double,C.c_int,C.c_int,
                                  C.POINTER(C.c_int),_DP,C.POINTER(C.c_double),_U64P]+err
        lib.phi6_advance.restype=C.c_int
        self.version=lib.phi6_backend_version().decode('ascii')
        if self.version!='phi6-cpu-v1-f64-mt19937_64-boxmuller':
            raise RuntimeError('unexpected native backend ABI/version')


def backend(library_path=None):
    if library_path is None:
        library_path=os.environ.get('PHI6_LIB') or isingemu.work_path('phi6/libphi6.so')
    path=Path(library_path)
    key=str(path.resolve())
    if key not in _BACKENDS:
        _BACKENDS[key]=_Backend(path)
    return _BACKENDS[key]


def _check(rc,error):
    if rc!=0:
        raise RuntimeError(error.value.decode('utf-8',errors='replace'))


def energy_force(x,theta,T,Tc,q=1,library_path=None):
    """Diagnostic API: reduced energy[B] and negative gradient[B,n,n]."""
    x=_array(x);B,n=_geometry(x);p=_parameters(theta);T=_array(T,(B,))
    out=np.empty(B,dtype=np.float64);force=np.empty_like(x);err=C.create_string_buffer(512)
    b=backend(library_path)
    rc=b.lib.phi6_energy_force(_pointer(x),B,n,_pointer(p),_pointer(T),float(Tc),int(q),_pointer(out),_pointer(force),err,len(err))
    _check(rc,err);return out,force


def sweep_given(x,a,b,c,k,dt,normals,uniforms,library_path=None):
    """One deterministic two-color sweep. Supplied draws have shape [2,B,n,n].

    Coefficients a,b,c,k,dt each have shape[B]. Noise inputs are standard normals;
    uniforms are in (0,1). Input x is preserved. Gaussian c=k=0 is allowed here.
    Returns (new_state, acceptance_fraction, overflow_rejections).
    """
    x=_array(x,copy=True);B,n=_geometry(x)
    coefficients=[_array(v,(B,)) for v in (a,b,c,k,dt)]
    normals=_array(normals,(2,B,n,n));uniforms=_array(uniforms,(2,B,n,n))
    if np.any((uniforms<=0)|(uniforms>=1)) or np.any(coefficients[-1]<=0):
        raise ValueError('uniforms in (0,1) and dt>0 required')
    accepted=C.c_uint64(0);invalid=C.c_uint64(0);err=C.create_string_buffer(512)
    lib=backend(library_path).lib
    rc=lib.phi6_sweep_given(_pointer(x),B,n,*[_pointer(v) for v in coefficients],_pointer(normals),_pointer(uniforms),
                           C.byref(accepted),C.byref(invalid),err,len(err))
    _check(rc,err)
    return x,accepted.value/x.size,invalid.value


class Phi6Kernel:
    """run_protocol kernel API with explicit native RNG and q2 fine state.

    One step always represents two microscopic sweeps. effective_dt is gamma/n;
    physical_substep_sweeps is 2/n. Every (temperature,n) seen is exposed in
    step_dt_table. A native failure invalidates this object; create a fresh one.
    """
    hist=1

    def __init__(self,theta,Tc,h=.01,refinement=1,max_substeps=4096,contract_seed=0,library_path=None):
        self.theta={k:float(theta[k]) for k in STATIC+KINETIC};self.params=_parameters(self.theta)
        if not math.isfinite(Tc) or Tc<=0 or not math.isfinite(h) or h<=0:
            raise ValueError('positive finite Tc/h required')
        if refinement not in (1,2) or not isinstance(max_substeps,int) or not 1<=max_substeps<=2**31-1:
            raise ValueError('invalid refinement/substep cap')
        if not isinstance(contract_seed,int) or contract_seed<0:
            raise ValueError('contract_seed must be a nonnegative integer')
        self.Tc,self.h,self.q,self.max_substeps=float(Tc),float(h),int(refinement),max_substeps
        self.contract_seed=contract_seed;self._backend=backend(library_path);self._engine=None
        self._generator_seed=None;self.rng_seed=None;self._state=None;self._shape=None;self._broken=False
        self.acceptance_sum=0.;self.steps=0;self.max_effective_dt=0.;self.max_physical_substep_sweeps=0.
        self.step_dt_table={};self.overflow_rejections=0;self.last_substeps=0

    @property
    def state(self):
        return None if self.q==1 or self._state is None else torch.from_numpy(self._state.copy())

    @property
    def binary_sha256(self):
        return self._backend.binary_sha256

    def close(self):
        if self._engine is not None:
            self._backend.lib.phi6_destroy(self._engine);self._engine=None
        self._broken=True

    def __del__(self):
        try:self.close()
        except Exception:pass

    def _seed(self,g):
        seed=int(g.initial_seed())
        if self._generator_seed is not None:
            if seed!=self._generator_seed:raise ValueError('generator seed changed on active native kernel')
            return
        payload=f'b3cpu-v1|contract={self.contract_seed}|torch_seed={seed}'.encode('ascii')
        self.rng_seed=int.from_bytes(hashlib.sha256(payload).digest()[:8],'little')
        err=C.create_string_buffer(512)
        self._engine=self._backend.lib.phi6_create(self.rng_seed,err,len(err))
        if not self._engine:raise RuntimeError(err.value.decode())
        self._generator_seed=seed

    @torch.no_grad()
    def step(self,ys,T,g,clamp=None):
        if self._broken:raise RuntimeError('native kernel invalidated/closed')
        if clamp is not None or not isinstance(ys,torch.Tensor) or not isinstance(T,torch.Tensor):
            raise ValueError('unclamped CPU torch state and temperatures required')
        if ys.device.type!='cpu' or T.device.type!='cpu' or ys.ndim!=4 or ys.shape[1]!=1 or T.ndim!=1:
            raise ValueError('CPU state [B,1,n,n] and temperature[B] required')
        coarse=_array(ys[:,0].detach().numpy());B,n=_geometry(coarse);temp=_array(T.detach().numpy(),(B,))
        if np.any(temp<=0):raise ValueError('temperature must be positive')
        if self._shape is None:self._shape=(B,n)
        elif self._shape!=(B,n):raise ValueError('cannot change geometry/batch of active native kernel')
        self._seed(g)
        if self.q==1:
            if self._state is None:self._state=coarse.copy()
            else:np.copyto(self._state,coarse)
        elif self._state is None:
            self._state=np.repeat(np.repeat(coarse,self.q,axis=1),self.q,axis=2)
        dt=np.empty(B,dtype=np.float64);steps=C.c_int(0);accept=C.c_double(0.);invalid=C.c_uint64(0)
        err=C.create_string_buffer(512)
        rc=self._backend.lib.phi6_advance(self._engine,_pointer(self._state),B,n*self.q,_pointer(self.params),_pointer(temp),
                 self.Tc,self.h,self.q,self.max_substeps,C.byref(steps),_pointer(dt),C.byref(accept),C.byref(invalid),err,len(err))
        if rc!=0:
            self._broken=True;_check(rc,err)
        self.overflow_rejections+=invalid.value
        if invalid.value:
            self._broken=True;raise FloatingPointError(f'native MALA rejected {invalid.value} nonfinite proposals')
        count=steps.value;self.last_substeps=count
        self.steps+=count;self.acceptance_sum+=accept.value*count
        self.max_effective_dt=max(self.max_effective_dt,float(dt.max()))
        self.max_physical_substep_sweeps=max(self.max_physical_substep_sweeps,2./count)
        unique_t,first_indices=np.unique(temp,return_index=True)
        for t,j in zip(unique_t,first_indices):
            d=dt[j]
            key=f'{float(t).hex()}|n={count}'
            self.step_dt_table[key]=dict(T=float(t),n_substeps=count,effective_dt=float(d),fine_mala_dt=float(d)*self.q**2,
                                         physical_substep_sweeps=2./count)
        if self.q==1:return torch.from_numpy(self._state.copy())
        projected=self._state.reshape(B,n,self.q,n,self.q).mean(axis=(2,4))
        return torch.from_numpy(projected)
