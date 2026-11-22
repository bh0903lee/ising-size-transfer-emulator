"""The held-out model zoo: natural variants along axes absent from the primary zoo (training-data volume,
training temperature range, source lattice size, depth; train.train_param options), and an intervention dose ladder on
checkpoint 101. Checkpoint 101 itself is a *reference* model (cfg['reference_models']): it is the base of the
interventions and of itune but is NOT a member of the zoo (cfg['models']); no job runs for it.

Every model exposes the interface of the emulator of the calibration study (lib/legacy_core), net(x, T) -> logits
[B, 5, l, l], so that the exact lookup table (sim.Table) and the rollout (sim.EmuSim) of that study are used unchanged.
Interventions:
  thermal / spatial / persistence (per site)  fsslib.interventions.probabilities, returned as log-probabilities
  wholelattice                                 lazy chain: with probability s the whole configuration is kept, otherwise one
                                               step of the base kernel (LazyEmuSim). Stationary law identical; clock x 1/(1-s).
"""
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .common import S, MJ, DATA_ROOT, p3path, load_json

KINDS = ('natural', 'existing', 'intervention', 'wholelattice')


def models(cfg):
    """The zoo (units of the gates). Reference models are not included."""
    return list(cfg['models'])


def model_by_id(cfg, mid):
    """Zoo member or reference model (the base checkpoint of the interventions)."""
    for m in list(cfg['models']) + list(cfg.get('reference_models', [])):
        if m['id'] == mid:
            return m
    raise KeyError(mid)


def depth_of(m):
    return int(m.get('n_hidden_1x1', 1))


def ckpt_path(cfg, out, m):
    if m['kind'] == 'natural':
        return Path(out) / f"train_{m['id']}.pt"
    if m['kind'] == 'existing':
        return p3path(m['path'])
    raise ValueError(m['kind'])


def lock_path(cfg, out, target):
    return Path(out) / 'itune' / f'lock_dnll{target:.4f}.json'


def stay_prob(clock_factor):
    """Whole-lattice persistence probability for a nominal clock factor f: expected steps per move = 1/(1-s) = f."""
    return 1. - 1. / float(clock_factor)


class InterventionNet(nn.Module):
    """log p of fsslib.interventions.probabilities(base, x, T, direction, strength)."""

    def __init__(self, base, direction, strength):
        super().__init__()
        if direction not in ('thermal', 'spatial', 'persistence'):
            raise ValueError(direction)
        self.base, self.direction, self.strength = base, direction, float(strength)

    def forward(self, x, T):
        from fsslib.interventions import probabilities
        return probabilities(self.base, x, T, self.direction, self.strength).clamp_min(1e-30).log()


def load_emu(path, hidden, n_hidden_1x1=1):
    from .train import make_emu
    net = make_emu(hidden, n_hidden_1x1).to(S.DEV)
    net.load_state_dict(torch.load(path, map_location=S.DEV, weights_only=True))
    return net.eval().requires_grad_(False)


def intervention_strength(cfg, out, m):
    lk = load_json(lock_path(cfg, out, m['target']))
    v = lk['variants'][m['direction']]
    return float(v['strength']), v


def build_net(cfg, out, m):
    """nn.Module with forward(x, T) -> logits. For 'wholelattice' this is the base net (laziness lives in the sim)."""
    if m['kind'] in ('natural', 'existing'):
        return load_emu(ckpt_path(cfg, out, m), int(m['hidden']), depth_of(m))
    base = build_net(cfg, out, model_by_id(cfg, m['base']))
    if m['kind'] == 'wholelattice':
        return base
    s, _ = intervention_strength(cfg, out, m)
    return InterventionNet(base, m['direction'], s).eval()


class LazyEmuSim(S.EmuSim):
    """Whole-lattice persistence: keep the entire coarse configuration with probability `stay`, else one base step.
    Uses the same generator (so checkpoint/resume through sim.run_chains is exact)."""

    def __init__(self, table, l, tidx, gen, stay):
        super().__init__(table, l, tidx, gen)
        if not 0. <= stay < 1.:
            raise ValueError('stay must be in [0, 1)')
        self.stay = float(stay)

    @torch.no_grad()
    def step(self, c):
        new = super().step(c)
        keep = torch.rand(c.shape[0], device=c.device, generator=self.gen) < self.stay
        return torch.where(keep[:, None, None], c, new)


def make_factory(cfg, out, m, T_list):
    """(L, tidx, gen) -> simulator on the coarse lattice of side L/2 (physical size L), as jobs.sim_factory."""
    net = build_net(cfg, out, m); tab = S.Table(net, T_list)
    if m['kind'] == 'wholelattice':
        st = stay_prob(m['clock_factor'])
        return lambda L, tix, gen: LazyEmuSim(tab, L // 2, tix, gen, st)
    return lambda L, tix, gen: S.EmuSim(tab, L // 2, tix, gen)


# ------------------------------------------------------------------------------------------------ one-step NLL

def site_nll(cfg, out, m, data, batch_size=256):
    """Per-transition site-mean categorical NLL (definition of jobs.job_train / interventions.site_scores).
    For whole-lattice persistence the transition law is (1-s) K(y|x) + s 1[y == x] on the whole lattice; its NLL per
    site is -log((1-s) exp(-n nll_K) + s 1[y==x]) / n with n sites."""
    from fsslib.interventions import site_scores
    if m['kind'] in ('natural', 'existing', 'wholelattice'):
        net = build_net(cfg, out, m) if m['kind'] != 'wholelattice' else build_net(cfg, out, model_by_id(cfg, m['base']))
        nll, _ = site_scores(net, data, 'baseline', 0., S.DEV, batch_size)
        if m['kind'] == 'wholelattice':
            nll = wholelattice_nll(nll, data, stay_prob(m['clock_factor']))
        return nll
    base = build_net(cfg, out, model_by_id(cfg, m['base'])); s, _ = intervention_strength(cfg, out, m)
    nll, _ = site_scores(base, data, m['direction'], s, S.DEV, batch_size)
    return nll


def wholelattice_nll(nll_base, data, stay):
    x, y = np.asarray(data['x']), np.asarray(data['y'])
    n = x.shape[1] * x.shape[2]; same = np.all(x.reshape(len(x), -1) == y.reshape(len(y), -1), axis=1)
    lk = math.log1p(-stay) - n * np.asarray(nll_base, float)
    logp = np.where(same, np.logaddexp(lk, math.log(stay) if stay > 0 else -np.inf), lk)
    return -logp / n
