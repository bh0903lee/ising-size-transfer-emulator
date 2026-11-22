"""Spatial phi^6 model A. No file access, source Tc only; no microscopic oracle.

Reduced free energy at mesh refinement q:
 F = sum[V(phi,T)/q^2 + kappa*(Tc/T)/2 * sum_forward (phi_i-phi_j)^2]
 V = a(T)*phi^2/2 + b*phi^4/4 + c6*phi^6/6,
 a(T)=a0+a1*(Tc/T-1)+a2*(Tc/T-1)^2, c6>0.
The mobility per two-sweep block is gamma0*exp(g1*(Tc/T-1)).
At refinement q the discrete mobility is gamma*q^2 (FDT noise sqrt(2h)).
Checkerboard MALA has the specified static invariant measure; physical dynamics
still require h convergence. Refining a stochastic field also changes its UV
regularization: the q=2 check is a *model sensitivity*, not a continuum theorem.
"""
import math
import torch

STATIC = ('a0', 'a1', 'a2', 'b', 'c6', 'kappa')
KINETIC = ('gamma0', 'g1')
DEFAULT = dict(a0=-1., a1=-2., a2=0., b=1., c6=.5, kappa=.8, gamma0=.08, g1=0.)


def neighbors(x):
    return sum(torch.roll(x, s, d) for d in (1, 2) for s in (-1, 1))


def coefficients(theta, T, Tc, q=1):
    r = Tc / T
    a = theta['a0'] + theta['a1']*(r-1) + theta['a2']*(r-1)**2
    return a[:, None, None]/q**2, theta['b']/q**2, theta['c6']/q**2, (theta['kappa']*r)[:, None, None]


def potential(x, a, b, c):
    return a*x**2/2 + b*x**4/4 + c*x**6/6


def gradient(x, a, b, c, k):
    return a*x + b*x**3 + c*x**5 + k*(4*x-neighbors(x))


def energy(x, theta, T, Tc, q=1):
    a, b, c, k = coefficients(theta, T, Tc, q)
    return (potential(x,a,b,c) + k/2*((x-torch.roll(x,1,1))**2+(x-torch.roll(x,1,2))**2)).sum((1,2))


def restrict(x, q):
    if q == 1:
        return x
    B, n, _ = x.shape
    return x.reshape(B,n//q,q,n//q,q).mean((2,4))


def mala(x, a, b, c, k, h, g):
    """One checkerboard sweep; same-color sites cannot be neighbors."""
    n = x.shape[-1]
    if n % 2 or n < 4:
        raise ValueError('periodic checkerboard needs even side >=4')
    ii = torch.arange(n, device=x.device)
    parity = (ii[:,None]+ii[None,:]) % 2
    accepted = torch.zeros((),device=x.device)
    for color in (0,1):
        nbr = neighbors(x)
        force = -(a*x+b*x**3+c*x**5+k*(4*x-nbr))
        noise = torch.sqrt(2*h)*torch.randn(x.shape,device=x.device,generator=g,dtype=x.dtype)
        y = x+h*force+noise
        reverse = y-h*(a*y+b*y**3+c*y**5+k*(4*y-nbr))
        delta = potential(y,a,b,c)-potential(x,a,b,c)+k*(2*(y*y-x*x)-(y-x)*nbr)
        logratio = -delta-((x-reverse)**2-noise**2)/(4*h)
        accept = (parity == color) & (torch.log(torch.rand(x.shape,device=x.device,generator=g,dtype=x.dtype)) < logratio.clamp(max=0))
        x = torch.where(accept,y,x)
        accepted += accept.sum()
    if not torch.isfinite(x).all():
        raise FloatingPointError('non-finite phi6 state')
    return x, accepted/x.numel()


class Phi6Kernel:
    """Read-only driven-protocol run_protocol kernel API; refinement state stays internal."""
    hist = 1

    def __init__(self, theta, Tc, h=.01, refinement=1, max_substeps=4096):
        self.theta = {k:float(theta[k]) for k in STATIC+KINETIC}
        if not all(math.isfinite(v) for v in self.theta.values()) or theta['c6'] <= 0 or theta['kappa'] <= 0 or theta['gamma0'] <= 0:
            raise ValueError('invalid stable phi6 parameters')
        if h <= 0 or refinement not in (1,2):
            raise ValueError('invalid integrator')
        self.Tc,self.h,self.q,self.max_substeps = float(Tc),float(h),refinement,max_substeps
        self.state = None
        self.acceptance_sum,self.steps = 0.,0
        self.max_effective_dt=0.
        self.step_dt_table={}

    @torch.no_grad()
    def step(self, ys, T, g, clamp=None):
        if clamp is not None or T.ndim != 1 or not torch.isfinite(T).all() or (T <= 0).any():
            raise ValueError('homogeneous positive temperature per chain required')
        coarse = ys[:,0]
        x = coarse if self.q == 1 else self.state
        if x is None:
            x = coarse.repeat_interleave(self.q,1).repeat_interleave(self.q,2)
        gamma = self.theta['gamma0']*torch.exp(self.theta['g1']*(self.Tc/T-1))*self.q**2
        n = max(1,math.ceil(float(gamma.max())/self.h-1e-7))
        if n > self.max_substeps:
            raise RuntimeError('substep cost cap exceeded; no clipping or silent clock change')
        h = (gamma/n)[:,None,None]
        self.max_effective_dt=max(self.max_effective_dt,float(h.max())/self.q**2)
        for t,d in set(zip(T.detach().cpu().tolist(),(gamma/n/self.q**2).detach().cpu().tolist())):
            self.step_dt_table[f'{float(t).hex()}|n={n}']=dict(T=float(t),n_substeps=n,effective_dt=d,
                fine_mala_dt=d*self.q**2,physical_substep_sweeps=2./n)
        a,b,c,k = coefficients(self.theta,T,self.Tc,self.q)
        for _ in range(n):
            x,acc = mala(x,a,b,c,k,h,g)
            self.acceptance_sum += float(acc); self.steps += 1
        self.state = x if self.q != 1 else None
        return restrict(x,self.q)
