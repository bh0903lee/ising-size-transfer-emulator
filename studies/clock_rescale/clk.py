"""E5 clock_rescale: is the H2 - H1 difference under driving separate from a one-parameter clock mismatch? (PLAN.md r4)

Usage:  python clk.py <stage> --cfg cfg.json --out OUT
        stages: plan | worker | driver | advance | score | statuscheck | status | freezelist | freeze

ARMS (per model seed; all nets are N13 checkpoints, nothing is trained here)
  <S>        the structure as N13 ran it (emulator step = 2 sweeps). Its driven rollouts are N13's files, copied by hash.
  <S>-clk    the same net with its clock factor c: one emulator step is taken to advance c x 2 sweeps of physical time.
  S = AR4-RF5 (N13 key AR4-RF5-retrain), AR4-RF5-H2, AR4-RF9, AR4-RF9-H2 (+ a final model from N13: cfg final_model).

STAGES
  clock  (GPU, small)   per net: c = exp(mean over (size, temperature) cells of log[tau_int,contract / tau_int,emulator]) of
                        m^2 at equilibrium, sizes 16 and 24, contract-0 temperatures inside the drive's range; both times by
                        h2hlib.stats.tau_int on series of the same record interval and length. Contract 0 only.
                        Also recorded: chain-bootstrap replicates of c, per-cell values, and the critical-quench curve
                        error before / after the rescale (a second, independent small-system view of the same clock).
                                                                              -> pred/clock_<S>_s<seed>.npz
  import (CPU, driver)  N13's unclocked rollouts of the two structures, byte copies verified against the N13 lock.
  emu    (GPU)          clocked rollouts at L = 128: dstr.run_driven_h (frozen N13 runner, any hist) with the schedule
                        function rebound to clock_schedule for the call: step k is driven at T(c tau (k + 1/2)) and the
                        observables are recorded at the step whose physical time c tau (k + 1) is nearest to each reference
                        record time; burn = round(burn / c) steps. At c = 1 this is bitwise dxi.run_driven (tests).
  lock -> truth -> score  as N13: one lock over pred/**, a NEW microscopic reference per period after the lock,
                        dstr.score_P (N13 estimators and contrasts).
INFORMATION FLOW. clock / emu read contract 0, cfg, the N13 nets and (emu) the locked-to-be clock file. Nothing but
`score` opens truth/. The N13 reference and the N13 score are never read.
"""
import argparse
import hashlib
import contextlib
import json
import os
import shutil
import sys
import threading
import time
import traceback
import uuid
import warnings
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
NEXT = HERE.parent
P3 = NEXT.parent
sys.path.insert(0, str(NEXT / 'drive_structure'))
import dstr  # noqa: E402  (N13 code, imported unchanged; adds driven_xi, protocol, headtohead to sys.path)
import importlib.util as _ilu  # noqa: E402
FRT_PY = NEXT / 'tau_rf' / 'frt.py'   # runtime guards shared with E4 (Audit r2-B), imported by path; frozen with this study
_s = _ilu.spec_from_file_location('clk_frt', FRT_PY); frt = _ilu.module_from_spec(_s); _s.loader.exec_module(frt)
import dxi  # noqa: E402
from dxi import (Interrupted, CardUnusable, _put_json, _read_json, _link, _link_json, claim, release, beat, owns, is_done, done_rec, make_done, adopt,  # noqa: E402
                 finish, failed_cards, fatal, card_id, gpu_preflight, truth_tag, truth_ready, truth_go, ckpts_of, proto_of)
import proto  # noqa: E402
import h2h  # noqa: E402
from h2hlib import lock  # noqa: E402
from h2hlib.contract import Contract, contract_id  # noqa: E402
from h2hlib.rollout import kernel_init_eq, kernel_run, quench_curve  # noqa: E402
from h2hlib.sim import DEV, TAU, gen, seed_of  # noqa: E402
from h2hlib.stats import tau_int  # noqa: E402

HOST = dxi.HOST
EM = dstr.EM
CLK = '-clk'


def resolve(rel):
    p = Path(rel)
    return p if p.is_absolute() else (HERE / p).resolve()


# ------------------------------------------------------------------------------------------------ design

def clocked(key):
    return key.endswith(CLK)


def src_model(cfg, name):
    """'<key>_s<seed>' -> '<structure>_s<seed>': the unclocked model (= the net and its clock file) behind any arm."""
    key, seed = dstr.split_model(name)
    return f'{dstr.struct_key(cfg, key)}_s{seed}'


def cfg_check(cfg):
    """Structure names parse; every structure has an N13 key and exactly one clocked arm '<S>-clk'; cfg n13.seeds equals
    N13's seeds of every key and each structure's seeds (cfg seeds, or seeds_by_key for an added final model) are N13 seeds; drive, periods, burn, chains, size and the stationarity / bootstrap settings equal N13's cfg (skipped
    for test configurations); contract = contract 0 of N13."""
    bad = []
    for n, st in cfg['structures'].items():
        if dstr.struct_of(n) != st or n not in cfg['n13']['keys'] or cfg.get('arms', {}).get(n + CLK, {}).get('struct') != n:
            bad.append(f'structure {n}')
    fm = set(cfg.get('final_model_applied', [])); fmk = fm | {n + CLK for n in fm}
    if set(cfg.get('arms', {})) != {n + CLK for n in cfg['structures']} or cfg.get('existing') != {} or set(cfg.get('seeds_by_key', {})) - fmk:
        bad.append('arms must be exactly <structure>-clk; no existing nets; seeds_by_key only for added final-model keys')
    for n in cfg['structures']:
        if dstr.seeds_of(cfg, n) != dstr.seeds_of(cfg, n + CLK) or not set(dstr.seeds_of(cfg, n)) <= set(cfg['n13']['seeds'].get(cfg['n13']['keys'].get(n), [])):
            bad.append(f'seeds of {n}: not N13 seeds of its key, or differ between the arms')
    if not cfg.get('smoke'):
        n13 = json.loads(resolve(cfg['n13']['cfg']).read_text())
        bad += [f'{k} differs from N13' for k in ('drive', 'periods', 'burn', 'chains', 'L', 'periodic', 'thresholds', 'nboot', 'n_halfsplit', 'J2') if cfg[k] != n13[k]]
        if cfg['contract_id'] != n13['contract_id'] or resolve(cfg['contract']) != dstr.resolve(n13['contract']):
            bad.append('contract')
        for st, key in cfg['n13']['keys'].items():
            if key not in list(n13['structures']) + list(n13.get('arms', {})) or sorted(cfg['n13']['seeds'].get(key, [])) != sorted(dstr.seeds_of(n13, key)) or dstr.spec(n13, key) != cfg['structures'].get(st) \
                    or set(n13.get('arms', {}).get(key, {})) - {'struct', 'note'}:   # a default-architecture, full-recipe N13 key
                bad.append(f'N13 key {key}')
        if cfg['rng_root'] == n13['rng_root'] or cfg['boot_label'] == n13['boot_label']:
            bad.append('RNG labels must differ from N13')
    cc = cfg['clock']
    if not (0 < cc['bounds'][0] < 1 < cc['bounds'][1] <= min(r['rec_every'] for r in cfg['periods'])) or cc['quench_t_max'] % TAU:
        bad.append('clock block (the upper bound of c may not exceed the smallest rec_every: record steps must stay distinct)')
    if bad:
        raise RuntimeError(f'configuration check failed: {bad}')
    return True


def expand(cfg):
    """Planned addition (r1): cfg final_model.structures lists the final model(s) chosen from N13. A structure already in
    cfg structures adds nothing. Each new S is added with its N13 key (its own name unless cfg n13.keys maps it), its clocked
    arm S-clk and the contrast S-clk - S; when S's H1 / H2 partner is also a structure and no decomposition of that pair
    exists, the H2 - H1 decomposition (five contrasts, as for RF5 / RF9) and the clock pair are added. Seeds: N13's seeds of
    the key (final_model.n13_seeds, else N13's cfg) within cfg seeds (seeds_by_key when they differ). Deterministic in
    (cfg, N13 cfg); an empty list returns cfg unchanged."""
    fm = [st for st in (cfg.get('final_model') or {}).get('structures') or [] if st not in cfg['structures']]
    if not fm:
        return cfg
    c = json.loads(json.dumps(cfg)); n13 = None; S = c['contrasts']['secondary']
    for st in fm:
        c['structures'][st] = dstr.struct_of(st); c['arms'][st + CLK] = dict(struct=st); key = c['n13']['keys'].setdefault(st, st)
        if key not in c['n13']['seeds']:
            sd = (cfg['final_model'].get('n13_seeds') or {}).get(key)
            if sd is None:
                n13 = n13 or json.loads(resolve(cfg['n13']['cfg']).read_text()); sd = dstr.seeds_of(n13, key)
            c['n13']['seeds'][key] = sorted(int(x) for x in sd)
        sd = [k for k in c['seeds'] if k in c['n13']['seeds'][key]]
        if sd != c['seeds']:
            c.setdefault('seeds_by_key', {}).update({st: sd, st + CLK: sd})
        S[f'FINAL_{st}_clk_minus_raw'] = dict(terms={st + CLK: 1, st: -1}, text=f'final model {st}: clock-corrected - as trained')
    have = [S[d['raw']]['terms'] if d['raw'] in S else c['contrasts']['primary'].get(d['raw'], {}).get('terms') for d in c.get('decomposition', {}).values()]
    for st in fm:
        sp = dstr.struct_of(st); h1, h2 = dstr.struct_name(sp['ar'], sp['rf'], 1), dstr.struct_name(sp['ar'], sp['rf'], 2); tag = f'FINAL_{h1}'
        if h1 in c['structures'] and h2 in c['structures'] and {h2: 1, h1: -1} not in have:
            S[f'{tag}_H2_minus_H1'] = dict(terms={h2: 1, h1: -1}, text=f'{h1}: H2 - H1, as trained'); S[f'{tag}_H2c_minus_H1c'] = dict(terms={h2 + CLK: 1, h1 + CLK: -1}, text=f'{h1}: H2 - H1, both clock-corrected')
            S[f'{tag}_H1c_minus_H1'] = dict(terms={h1 + CLK: 1, h1: -1}, text=f'{h1} H1: clocked - as trained'); S[f'{tag}_H2c_minus_H2'] = dict(terms={h2 + CLK: 1, h2: -1}, text=f'{h2}: clocked - as trained')
            S[f'{tag}_interaction'] = dict(terms={h2 + CLK: 1, h1 + CLK: -1, h2: -1, h1: 1}, text=f'{h1}: (H2c - H1c) - (H2 - H1)')
            c.setdefault('decomposition', {})[tag] = dict(raw=f'{tag}_H2_minus_H1', clocked=f'{tag}_H2c_minus_H1c', h1_clock=f'{tag}_H1c_minus_H1', h2_clock=f'{tag}_H2c_minus_H2', interaction=f'{tag}_interaction')
            c['clock'].setdefault('pairs', []).append([h1, h2]); have.append({h2: 1, h1: -1})
    c['final_model_applied'] = fm
    return c


# ------------------------------------------------------------------------------------------------ N13 inputs

def n13_out(cfg):
    return resolve(cfg['n13']['out'])


def n13_lock_trusted(cfg):
    """M3: N13's LOCK.json is written by open('x') + json.dump (h2hlib.lock.create; not atomic on NFS); its ledger entry
    (OUT/LOCK_LEDGER.txt) is appended only after the file is complete. Trusted iff the ledger has exactly one entry for
    this lock path and it carries the current hash of LOCK.json."""
    o = n13_out(cfg); lp = o / 'LOCK.json'
    if not lp.exists():
        return False
    try:
        return lock._ledger_entries(o / 'LOCK_LEDGER.txt', lp) == [lock.sha256(lp)]
    except OSError:
        return False


N13_MARKER = 'N13_INPUTS_OK.json'


def n13_ready(cfg, out):
    """Jobs that read N13's outputs start only after the driver validated them once on the CPU (validate_n13) and
    published OUT/N13_INPUTS_OK.json (M3: an input error is a study stop, never a card fault)."""
    mk = Path(out) / N13_MARKER
    return mk.exists() and marker_ok(cfg, mk)


MARKER_SCHEMA = 'clock_rescale_n13_inputs_v2'
_LOCKSHA = {}


def n13_lock_sha(cfg):
    """sha256 of N13's LOCK.json (memoised on path, mtime and size)."""
    p = n13_out(cfg) / 'LOCK.json'; st = p.stat(); k = (str(p), st.st_mtime_ns, st.st_size)
    if k not in _LOCKSHA:
        _LOCKSHA.clear(); _LOCKSHA[k] = lock.sha256(p)
    return _LOCKSHA[k]


def n13_inputs(cfg):
    """The N13 artifacts this study reads: net and manifest of every model, and every unclocked rollout to import."""
    o = []
    for st, key in cfg['n13']['keys'].items():
        if st in cfg['structures']:
            for seed in dstr.seeds_of(cfg, st):
                o += [f'pred/models/{key}_s{seed}/net.pt', f'pred/models/{key}_s{seed}/net.manifest.json']
    for j in [j for j in jobs(cfg) if j['stage'] == 'import']:
        st, seed = dstr.split_model(j['role']); o.append(f"pred/{cfg['n13']['keys'][st]}_s{seed}_P{j['P']}_L{j['L']}.npz")
    return o


def n13_fingerprint(cfg):
    d = dict(keys=cfg['n13']['keys'], seeds=cfg['n13'].get('seeds'), structures=cfg['structures'], contract_id=cfg['contract_id'], clock_sizes=cfg['clock']['sizes'], inputs=n13_inputs(cfg))
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def marker_ok(cfg, mk):
    """R2B-C-M03: a marker is valid only for this schema, the CURRENT N13 lock, this configuration and the full input list."""
    m = _read_json(mk)
    try:
        return isinstance(m, dict) and m.get('schema') == MARKER_SCHEMA and n13_lock_trusted(cfg) and m.get('n13_lock_sha256') == n13_lock_sha(cfg) \
            and m.get('cfg_fingerprint') == n13_fingerprint(cfg) and sorted(m.get('files', {})) == sorted(n13_inputs(cfg))
    except OSError:
        return False


def validate_n13(cfg, out):
    """Driver, CPU, once (M3; R2B-C-M03): N13's lock is complete (ledger); every N13 net used passes n13_check (net AND
    manifest locked with their hashes, manifest content); every unclocked rollout to import is locked with its hash; no key
    used is in N13's locked FAILED_KEYS.json (read through its lock hash). Publishes OUT/N13_INPUTS_OK.json (exclusive) with
    the schema, the N13 lock hash, the configuration fingerprint and every checked file; raises on any error (driver
    FAILED). An existing marker that does not match the current schema / N13 lock / configuration / input list is not
    overwritten: stale input, raise. Returns the marker record, or None while the N13 lock is not yet trusted."""
    out = Path(out); mk = out / N13_MARKER
    if mk.exists():
        if marker_ok(cfg, mk):
            return _read_json(mk)
        raise RuntimeError(f'{mk}: stale N13 input marker (schema, N13 lock, configuration or input list changed); a person must check and move it aside')
    if not n13_lock_trusted(cfg):
        return None
    o = n13_out(cfg); L = json.loads((o / 'LOCK.json').read_text()); files = {}
    fk = 'pred/FAILED_KEYS.json'; failed = frt.locked_json(o, fk, L['predictions'][fk])['keys'] if fk in L['predictions'] else {}
    for st, key in cfg['n13']['keys'].items():
        if st not in cfg['structures']:
            continue
        if key in failed:
            raise RuntimeError(f'N13 key {key} is in N13 FAILED_KEYS.json: its checkpoints cannot be used')
        for seed in dstr.seeds_of(cfg, st):
            path, sha = n13_check(cfg, f'{st}_s{seed}'); files[str(path.relative_to(o))] = sha
            mrel = f'pred/models/{key}_s{seed}/net.manifest.json'; files[mrel] = L['predictions'][mrel]
    for j in [j for j in jobs(cfg) if j['stage'] == 'import']:
        st, seed = dstr.split_model(j['role']); p, sha = n13_locked(cfg, f"pred/{cfg['n13']['keys'][st]}_s{seed}_P{j['P']}_L{j['L']}.npz"); files[str(p.relative_to(o))] = sha
    out.mkdir(parents=True, exist_ok=True)
    _link_json(mk, dict(schema=MARKER_SCHEMA, n13_lock_sha256=n13_lock_sha(cfg), cfg_fingerprint=n13_fingerprint(cfg), files=files, host=HOST, t=time.time()))
    return _read_json(mk)


def n13_locked(cfg, rel):
    """Path of a file of N13's locked prediction set, after checking that its current hash is the locked one."""
    out = n13_out(cfg); L = json.loads((out / 'LOCK.json').read_text()); sha = lock.sha256(out / rel)
    if L['predictions'].get(rel) != sha:
        raise RuntimeError(f'N13 file {rel} is not in the N13 lock with its current hash')
    return out / rel, sha


def n13_check(cfg, name):
    """(path, sha256) of the N13 checkpoint of an unclocked model '<structure>_s<seed>', checked without loading it: in the
    N13 lock with its current hash; manifest = contract 0, the recipe's training sizes with quench frames, this structure
    and seed; a base model of the default architecture (never an '-ext' arm or matched control)."""
    st, seed = dstr.split_model(name); key = cfg['n13']['keys'][st]; s = cfg['structures'][st]
    path, sha = n13_locked(cfg, f'pred/models/{key}_s{seed}/net.pt'); mrel = f'pred/models/{key}_s{seed}/net.manifest.json'
    _, msha = n13_locked(cfg, mrel); man = frt.locked_json(n13_out(cfg), mrel, msha)   # R2B-C-M03: the manifest itself must be N13's locked bytes
    want = dict(net_sha256=sha, contract_id=cfg['contract_id'], key=key, struct=st, seed=seed, train_on_quench=True, **s)
    bad = [k for k, v in want.items() if man.get(k) != v]
    if bad or man.get('same_as_base') or man.get('arch') or key.endswith(dstr.EXT) or sorted(man.get('train_sizes', [])) != sorted(cfg['clock']['sizes']):   # base model, default architecture
        raise RuntimeError(f'N13 net {key}_s{seed}: check failed: {bad}')
    return path, sha


def n13_kernel(cfg, name):
    """The N13 checkpoint of an unclocked model (n13_check, then loaded). Returns (kernel, sha256)."""
    path, sha = n13_check(cfg, name); s = cfg['structures'][dstr.split_model(name)[0]]
    k = dstr.factory_of(s)(); k.emu.load_state_dict(torch.load(path, map_location=DEV), strict=True); k.eval()
    return k, sha


def import_n13(cfg, out, say=print):
    """Unclocked arms: N13's rollout files pred/<N13 key>_s<seed>_P<P>_L<L>.npz, copied byte for byte to
    pred/<structure>_s<seed>_P<P>_L<L>.npz (exclusive link; done record with the source). Returns True when all exist."""
    for j in [j for j in jobs(cfg) if j['stage'] == 'import' and not is_done(out, j)]:
        st, seed = dstr.split_model(j['role']); src, sha = n13_locked(cfg, f"pred/{cfg['n13']['keys'][st]}_s{seed}_P{j['P']}_L{j['L']}.npz")
        (out / 'tmp').mkdir(parents=True, exist_ok=True); (out / 'pred').mkdir(exist_ok=True); (out / 'done').mkdir(exist_ok=True)
        tmp = out / 'tmp' / f"{j['id']}.{HOST}.{os.getpid()}.{uuid.uuid4().hex[:6]}.npz"; shutil.copyfile(src, tmp); _link(tmp, out / j['file'])
        if lock.sha256(out / j['file']) != sha:
            raise RuntimeError(f"{j['file']}: differs from the N13 file")
        make_done(out, j, dict(job=j['id'], imported_from=str(src), n13_lock_sha256=lock.sha256(n13_out(cfg) / 'LOCK.json'), host=HOST), sha, say)
    return True


# ------------------------------------------------------------------------------------------------ jobs

def jobs(cfg):
    """clock: one per (structure, seed); import: unclocked model x period (N13's file); emu: clocked model x period;
    truth: period. blocks of a clocked run are known only once its clock exists (nominal count here)."""
    J = []; L = cfg['L']
    for st in cfg['structures']:
        for k in dstr.seeds_of(cfg, st):
            J.append(dict(stage='clock', role=f'{st}_s{k}', id=f'clock_{st}_s{k}', file=f'pred/clock_{st}_s{k}.npz', blocks=0, deps=[]))
    for r in cfg['periods']:
        P = r['P']; p = proto_of(cfg, P); nb = cfg['burn'] + p['period'] * p['n_periods'] // TAU; nr = len(proto.schedule(p)[1])
        for name, key, seed, _ in dstr.models(cfg):
            J.append(dict(stage='emu' if clocked(key) else 'import', role=name, P=P, L=L, chains=cfg['chains'], id=f'{name}_P{P}_L{L}', file=f'pred/{name}_P{P}_L{L}.npz',
                          deps=[f'clock_{src_model(cfg, name)}'] if clocked(key) else [], hist=dstr.spec(cfg, key)['hist'], blocks=nb, nrec=nr))
        J.append(dict(stage='truth', role='truth', P=P, L=L, chains=cfg['chains'], id=f'truth_P{P}_L{L}', file=f'truth/truth_P{P}_L{L}.npz', deps=[], blocks=nb, nrec=nr))
    if len({j['id'] for j in J}) != len(J):
        raise RuntimeError('duplicate job ids')
    return J


def ready(cfg, out, j):
    if j['stage'] == 'truth':
        return truth_ready(out)
    if oob_file(out, src_model(cfg, j['role'])).exists():
        return False
    return n13_ready(cfg, out) and all(is_done(out, dict(id=d, file=f"pred/{d}.npz")) for d in j['deps'])


def exhausted(out, j, cfg):
    return len(failed_cards(out, j)) > cfg['jobs']['retries'] and not is_done(out, j)


# ------------------------------------------------------------------------------------------------ clock fit (contract 0 only)

@torch.no_grad()
def eq_series(kernel, L, Ts, chains, burn, nrec, label):
    """Equilibrium rollout at fixed temperatures: m [nrec, len(Ts), chains] (float64) after `burn` steps; start and stepping
    as h2hlib.rollout.eq_curve (kernel_init_eq, kernel_run). RNG: gen(*label)."""
    g = gen(*label); T = np.repeat(np.asarray(Ts, float), chains); B = len(T); M = torch.zeros(nrec, B, device=DEV)
    Tt = torch.as_tensor(T, dtype=torch.float32, device=DEV)

    def obs(i, y):
        if i >= burn:
            M[i - burn] = y.mean((1, 2))
    kernel_run(kernel, kernel_init_eq(B, L // 2, g), burn + nrec, lambda k: Tt, g, obs)
    return M.cpu().numpy().astype(np.float64).reshape(nrec, len(Ts), chains)


def frames_m(fr):
    """m [nframes, chains] (float64) of stored coarse frames (int8, value 2 y + 2)."""
    return np.concatenate([((fr[a:a + 200].float() - 2) / 2).mean((2, 3)).numpy() for a in range(0, fr.shape[0], 200)]).astype(np.float64)


def tau_cell(m):
    """(tau_int of m^2 in records, window closed?) of a series m [nrec, chains]: h2hlib.stats.tau_int (Sokal window c = 6,
    chain-centred), the project's estimator."""
    t, closed = tau_int(np.asarray(m, np.float64) ** 2)
    return t, bool(closed)


def clock_factor(te, tr, ok, tau_min):
    """The clock factor of one model from per-cell integrated times (records): cells are eligible iff both windows closed
    (ok) and the CONTRACT's time tr >= tau_min records (short times are not resolved by the record interval; a rule on
    the contract data alone). c = exp(mean over eligible cells of log(tr / te)): c < 1 = the emulator is slow (one step
    advances less than tau sweeps). Returns (c, eligible mask, per-cell log ratios)."""
    te, tr = np.asarray(te, float), np.asarray(tr, float); el = np.asarray(ok, bool) & (tr >= tau_min) & np.isfinite(te) & np.isfinite(tr) & (te > 0)
    with np.errstate(all='ignore'):
        lr = np.log(tr / te)
    if not el.any():
        raise RuntimeError('clock fit: no eligible cell')
    return float(np.exp(lr[el].mean())), el, lr


def quench_rescaled(ts, m2e, m2r, c, lo, hi):
    """RMS over reference times t of log<m^2>_emu - log<m^2>_ref after the rescale: the emulator's curve m2e, recorded after
    steps ts / TAU, is placed at the physical times c ts and interpolated linearly in (log t, log m2) onto the reference
    times ts. Only reference times in [hi ts[0], lo ts[-1]] are used ([lo, hi] = the allowed range of c), so the SAME
    times enter for every c. Returns (rms, n times)."""
    ts = np.asarray(ts, float); w = (ts >= hi * ts[0]) & (ts <= lo * ts[-1])
    d = np.interp(np.log(ts[w]), np.log(c * ts), np.log(np.asarray(m2e, float))) - np.log(np.asarray(m2r, float)[w])
    return float(np.sqrt(np.mean(d ** 2))), int(w.sum())


class ClockOutOfBounds(RuntimeError):
    """A fitted clock factor outside cfg clock.bounds: a property of the model (deterministic: the same on every card), so
    it is NOT a card failure (GPU fault policy). The worker records it in OUT/CLOCK_OUT_OF_BOUNDS_<model>.json and stops
    taking that job; the driver then stops the study for an author decision (no silent clamp)."""

    def __init__(s, msg, rec):
        super().__init__(msg); s.rec = rec


def oob_file(out, src):
    return Path(out) / f'CLOCK_OUT_OF_BOUNDS_{src}.json'


def clock_boot(BE, BR, el):
    """R2B-E5-m01: chain-bootstrap replicates of c on the FIXED cell set el of the point estimate. A replicate is valid only
    if EVERY selected cell has closed windows in it (no silent drop of cells). Strict policy (declared in PLAN): if any
    replicate is invalid, no bootstrap interval is formed (c_boot empty; ci95 None) and the coverage and per-replicate valid
    cell counts are recorded; invalid replicates are never filled with the point estimate. The applied c is unchanged.
    Returns (c_boot [n_boot] or [], dict(coverage, valid_cells_per_boot, n_cells))."""
    BE, BR = np.asarray(BE, float), np.asarray(BR, float); el = np.asarray(el, bool)
    with np.errstate(all='ignore'):
        logb = np.log(BR[el] / BE[el])                                   # [n_cells, n_boot]
    fin = np.isfinite(logb); valid = fin.all(axis=0) if fin.size else np.zeros(BE.shape[1] if BE.ndim == 2 else 0, bool)
    info = dict(coverage=float(valid.mean()) if valid.size else 0., valid_cells_per_boot=fin.sum(axis=0).astype(np.int64), n_cells=int(el.sum()))
    return (np.exp(logb.mean(axis=0)) if valid.size and valid.all() else np.array([], float)), info


def check_clock_finite(arrs, name):
    """GPU fault policy item 3 for a clock file: c, the per-cell times and log ratios of eligible cells and the quench curves
    must be finite (c_boot holds finite values or is empty - clock_boot's strict rule)."""
    bad = ['c'] if not np.isfinite(arrs['c']) else []
    el = np.asarray(arrs['eligible'], bool)
    bad += [k for k in ('tau_emu', 'tau_ref', 'log_ratio') if not np.isfinite(np.asarray(arrs[k], float)[el]).all()]
    bad += [k for k, v in arrs.items() if k.startswith('q_m2_') and not np.isfinite(v).all()]
    if bad:
        raise RuntimeError(f'{name}: non-finite output in {bad} (GPU fault policy: counted as a failure of this card)')


def run_clock(cfg, out, j):
    """The clock file of one N13 net (see the module docstring). Equilibrium: per size L in clock.sizes and per contract
    temperature T in [clock.T_lo, clock.T_hi] (wide and fine grids), emulator series of clock.chains chains, clock.burn
    steps burn, as many recorded steps as the contract has frames; reference = ALL contract chains of that temperature
    (the clock is a single number per model and a property of the reference dynamics is being matched, not a model being
    selected). RNG labels (rng_root, 'clock', model, L), (rng_root|clockq, 'clock|model', L); bootstrap RandomState of
    seed_of(rng_root, 'clockboot', model). c outside clock.bounds raises ClockOutOfBounds (no silent clamp; not a card
    failure)."""
    cc = cfg['clock']; name = j['role']; k, sha = n13_kernel(cfg, name); C = dstr.contract_of(cfg); t0 = time.time()
    rs = np.random.RandomState(seed_of(cfg['rng_root'], 'clockboot', name) % 2 ** 32); nb = cc['nboot']; cells = []; arrs = {}
    for L in cc['sizes']:
        fr, T, _ = C.training_data([L], quench=False)[0]; Tn = np.asarray(T, float); mr = frames_m(fr); nrec = fr.shape[0]; del fr
        for n_ in (f'eq_wide_L{L}', f'eq_fine_L{L}'):
            C._cache.pop(n_, None)   # (Audit r2-B section 9: keep only the m series, not the frames)
        grid = np.array([x for x in np.unique(np.round(Tn, 7)) if cc['T_lo'] <= x <= cc['T_hi']])
        M = eq_series(k, L, grid, cc['chains'], cc['burn'], nrec, (cfg['rng_root'], 'clock', name, L))
        for i, x in enumerate(grid):
            me, mx = M[:, i], mr[:, np.isclose(Tn, x)]; (te, ce), (tr, cr) = tau_cell(me), tau_cell(mx); be, br = np.full(nb, np.nan), np.full(nb, np.nan)
            for b in range(nb):   # chains resampled with replacement, emulator and contract independently
                a, c_ = tau_cell(me[:, rs.randint(0, me.shape[1], me.shape[1])]); u, v = tau_cell(mx[:, rs.randint(0, mx.shape[1], mx.shape[1])])
                be[b], br[b] = (a if c_ else np.nan), (u if v else np.nan)
            cells.append(dict(L=L, T=float(x), fine=bool(np.isclose(np.asarray(C.meta['T_fine'], float), x).any()), te=te, tr=tr, ok=ce and cr, be=be, br=br,
                              m2e=float((me ** 2).mean()), m2r=float((mx ** 2).mean())))
        if cc.get('quench_chains'):
            q = C.load(f'quench_L{L}'); ts = np.arange(TAU, cc['quench_t_max'] + 1, TAU); mq = frames_m(q['frames'])
            e = quench_curve('emu', k, L, float(q['T'][0]), cc['quench_chains'], ts, f'clock|{name}', label=cfg['rng_root'] + '|clockq')
            arrs.update({f'q_t_L{L}': ts, f'q_m2_emu_L{L}': (e['m'].astype(np.float64) ** 2).mean(1), f'q_m2_ref_L{L}': (mq[ts // TAU] ** 2).mean(1)}); C._cache.pop(f'quench_L{L}', None); del q
    te, tr, ok = (np.array([x[q] for x in cells]) for q in ('te', 'tr', 'ok')); c, el, lr = clock_factor(te, tr, ok, cc['tau_min_frames'])
    BE, BR = np.array([x['be'] for x in cells]), np.array([x['br'] for x in cells])
    cb, binfo = clock_boot(BE, BR, el)
    if not (cc['bounds'][0] <= c <= cc['bounds'][1]):
        raise ClockOutOfBounds(f'{name}: clock factor {c:.4f} outside the allowed range {cc["bounds"]}', dict(model=name, c=c, bounds=cc['bounds'], n_cells=int(el.sum()), net_sha256=sha))
    arrs.update(c=np.float64(c), c_boot=cb, cell_L=np.array([x['L'] for x in cells]), cell_T=np.array([x['T'] for x in cells]), cell_fine=np.array([x['fine'] for x in cells]), cell_m2_emu=np.array([x['m2e'] for x in cells]), cell_m2_ref=np.array([x['m2r'] for x in cells]), boot_coverage=np.float64(binfo['coverage']), boot_valid_cells=binfo['valid_cells_per_boot'], tau_emu=te, tau_ref=tr, closed=ok, eligible=el, log_ratio=lr,
                meta=json.dumps(dict(job=j['id'], model=name, net_sha256=sha, contract_id=cfg['contract_id'], clock=cc, record_sweeps=TAU), sort_keys=True))
    check_clock_finite(arrs, j['id'])
    return arrs, dict(job=j['id'], host=HOST, gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), device=torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu',
                      seconds_this_attempt=time.time() - t0, net_sha256=sha, clock=c, n_cells=int(el.sum()))


SENS = ('critical_only', 'L24_only', 'quench_collapse')


def quench_collapse(d, lo, hi, n=401):
    """Recorded sensitivity: the c in [lo, hi] (log-spaced grid of n points) that minimises the critical-quench log error,
    sqrt(mean over sizes of quench_rescaled(...)^2), on the common time window. None without quench curves."""
    Ls = [k[len('q_t_L'):] for k in d if k.startswith('q_t_L')]
    if not Ls:
        return None
    grid = np.exp(np.linspace(np.log(lo), np.log(hi), n))
    err = [np.sqrt(np.mean([quench_rescaled(d[f'q_t_L{L}'], d[f'q_m2_emu_L{L}'], d[f'q_m2_ref_L{L}'], c, lo, hi)[0] ** 2 for L in Ls])) for c in grid]
    return float(grid[int(np.argmin(err))])


def clock_summary(d, cc):
    """Readable summary of a clock npz: c (the APPLIED, primary definition), percentile 95% interval of the chain bootstrap,
    eligible cells, SD of the per-cell log ratios (how well ONE factor describes all cells), c per size, quench error before /
    after the rescale, and three RECORDED sensitivities that are not applied: the same estimator on the fine (critical)
    grid cells only and on the L = 24 cells only, and the quench-curve collapse c (quench_collapse)."""
    el = d['eligible'].astype(bool); lr = d['log_ratio'][el]; cb = np.asarray(d['c_boot'], float); c = float(d['c']); f = dstr._fnum
    sub = lambda m: f(np.exp(d['log_ratio'][el & m].mean())) if (el & m).any() else None
    o = dict(c=c, ci95=[float(np.percentile(cb, 2.5)), float(np.percentile(cb, 97.5))] if len(cb) > 1 and np.isfinite(cb).all() else None,
             boot_coverage=f(d['boot_coverage']) if 'boot_coverage' in d else None, boot_note='fixed cell set; interval only if every replicate has every selected cell (R2B-E5-m01); conditional on the selected cells',
             n_cells=int(el.sum()), n_cells_total=int(len(el)),
             cell_log_sd=f(lr.std(ddof=1)) if len(lr) > 1 else None, c_by_L={str(int(L)): sub(d['cell_L'] == L) for L in np.unique(d['cell_L']) if (el & (d['cell_L'] == L)).any()},
             tau_ref_range=[f(d['tau_ref'][el].min() * TAU), f(d['tau_ref'][el].max() * TAU)], quench={})
    lo, hi = cc['bounds']
    for k in [k for k in d if k.startswith('q_t_L')]:
        L = k[len('q_t_L'):]; r1, n = quench_rescaled(d[k], d[f'q_m2_emu_L{L}'], d[f'q_m2_ref_L{L}'], 1.0, lo, hi); rc, _ = quench_rescaled(d[k], d[f'q_m2_emu_L{L}'], d[f'q_m2_ref_L{L}'], c, lo, hi)
        o['quench'][L] = dict(rms_log_c1=r1, rms_log_c=rc, n_times=n)
    fine = d['cell_fine'].astype(bool) if 'cell_fine' in d else np.zeros(len(el), bool)
    o['sensitivity'] = dict(critical_only=sub(fine), L24_only=sub(d['cell_L'] == 24), quench_collapse=quench_collapse(d, lo, hi))
    o['sensitivity_note'] = 'recorded only; the applied clock is c'
    if 'cell_m2_emu' in d:   # m5: does the per-cell time ratio track a static mismatch (shifted effective Tc) rather than a clock?
        with np.errstate(all='ignore'):
            sl = np.log(d['cell_m2_emu'] / d['cell_m2_ref'])[el]
        ok_ = np.isfinite(sl) & np.isfinite(lr)
        o['static'] = dict(log_m2_ratio_mean=f(sl[ok_].mean()) if ok_.any() else None, log_m2_ratio_sd=f(sl[ok_].std(ddof=1)) if ok_.sum() > 1 else None,
                           corr_log_tau_ratio_vs_log_m2_ratio=f(np.corrcoef(lr[ok_], sl[ok_])[0, 1]) if ok_.sum() > 2 and lr[ok_].std() > 0 and sl[ok_].std() > 0 else None,
                           note='per eligible cell: log(<m^2>_emu / <m^2>_ref) and its correlation with log(tau_ref / tau_emu); a strong correlation means the fitted "clock" also absorbs a static mismatch')
    return o


# ------------------------------------------------------------------------------------------------ clocked driven rollout

def clock_arrays(base, c):
    """(T_k, record steps, nominal record times) of a clocked run of the nominal protocol `base`: emulator step k advances
    c TAU sweeps, so it is driven at T(c TAU (k + 1/2)); the record for the nominal time t_i (the reference's record
    times) is taken after the step whose end time c TAU (k + 1) is nearest to t_i (|difference| <= c TAU / 2). At c = 1
    this is proto.schedule(base) exactly."""
    Tk0, rec0, ts0 = proto.schedule(base); c = float(c)
    k = np.rint(ts0 / (c * TAU)).astype(int) - 1
    if k[0] < 0 or np.any(np.diff(k) <= 0):
        raise ValueError(f'clock factor {c}: record steps are not distinct (c must be < rec_every)')
    K = int(k[-1]) + 1
    return proto.T_of_s(base, c * TAU * (np.arange(K) + .5)), k, ts0


def clock_proto(p, c):
    """The protocol dict handed to dstr.run_driven_h for a clocked run of the nominal protocol p. The runner uses a protocol
    for three things: schedule(p) (rebound to clock_schedule), the run signature of its checkpoints, and its segment
    cuts burn + j (period // TAU), j = 0..n_periods, the last of which must be the final step: so period := K TAU and
    n_periods := 1 (K = number of emulator steps). The nominal period and cycle count travel as base_*."""
    K = len(clock_arrays(p, c)[0])
    return dict(name=f"{p['name']}|clock", kind=p['kind'], T_mid=p['T_mid'], amp=p['amp'], period=K * TAU, n_periods=1, rec_every=p['rec_every'],
                clock=float(c), base_period=p['period'], base_n_periods=p['n_periods'])


def clock_schedule(q):
    """Replacement of proto.schedule inside dstr.run_driven_h (clock_ctx): a clock_proto dict -> clock_arrays of its
    nominal protocol; any other protocol -> proto.schedule unchanged."""
    if 'clock' not in q:
        return proto.schedule(q)
    base = dict(kind=q['kind'], T_mid=q['T_mid'], amp=q['amp'], period=q['base_period'], n_periods=q['base_n_periods'], rec_every=q['rec_every'])
    return clock_arrays(base, q['clock'])


_CTX = threading.Lock()


@contextlib.contextmanager
def clock_ctx():
    """Rebind dstr.schedule (the name dstr.run_driven_h looks up at call time) to clock_schedule for the block."""
    if dstr.schedule is not proto.schedule or not _CTX.acquire(blocking=False):
        raise RuntimeError('clock_ctx: dstr.schedule is already rebound')
    try:
        dstr.schedule = clock_schedule
        yield
    finally:
        dstr.schedule = proto.schedule; _CTX.release()


def run_clocked(kernel, L, p, c, chains, burn, label, **kw):
    """Clocked driven rollout: dstr.run_driven_h on clock_proto(p, c) with burn round(burn / c) steps at T_k[0]. Output as
    the runner's, with t = the nominal record times (so every estimator sees the reference's time grid), T = the nominal
    applied temperatures of proto.schedule(p) (the reference's T grid: loop areas are polygons over the same
    temperatures), and extra arrays T_applied (the temperature of the recorded emulator step) and t_emu (its physical
    time c TAU (k + 1))."""
    q = clock_proto(p, c); nb = int(round(burn / float(c)))
    with clock_ctx():
        r = dstr.run_driven_h('emu', kernel, L, q, chains, nb, label, **kw)
    Tk0, rec0, ts0 = proto.schedule(p); _, k, _ = clock_arrays(p, c)
    if not np.array_equal(r['t'], ts0):
        raise RuntimeError('clocked run: record times differ from the nominal protocol')
    r['T_applied'] = r['T']; r['T'] = Tk0[rec0]; r['t_emu'] = float(c) * TAU * (k + 1.)
    return r, q, nb


def read_clock(cfg, out, src):
    """(c, sha256) of the published clock file of an unclocked model; the file must match its done record."""
    f = out / f'pred/clock_{src}.npz'; sha = lock.sha256(f); dr = done_rec(out, dict(id=f'clock_{src}'))
    if not dr or dr['sha256'] != sha:
        raise RuntimeError(f'{f}: no matching done record')
    with np.load(f) as z:
        return float(z['c']), sha


def run_emu(cfg, out, j, token, log=None, progress=None, abort=None):
    """Clocked emu job: N13 net of the arm's structure, its clock factor from the published clock file, RNG label
    (rng_root, model, 'P<P>', L). Returns (arrays incl. deterministic meta, run facts)."""
    name = j['role']; src = src_model(cfg, name); kernel, sha = n13_kernel(cfg, src); c, csha = read_clock(cfg, out, src); p = proto_of(cfg, j['P']); jc = cfg['jobs']
    label = (cfg['rng_root'], name, f"P{j['P']}", j['L']); t0 = time.time(); (out / 'ckpt').mkdir(exist_ok=True); lin = []
    r, q, nb = run_clocked(kernel, j['L'], p, c, j['chains'], cfg['burn'], label, J2=cfg['J2'], ckpt=out / 'ckpt' / f"{j['id']}.{token}.pt", resume=frt.safe_ckpts(ckpts_of, out, j, log or print),
                           ckpt_min_s=jc['ckpt_min_s'], seg_max=jc['seg_max'], chunk=cfg['fft_chunk'], log=log, progress=progress, remove_ckpt=False, abort=abort, lineage=lin,
                           who=dict(token=token, device=torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu'))
    meta = dict(job=j['id'], chains=j['chains'], burn=nb, burn_nominal=cfg['burn'], protocol=p, runner_protocol=q, clock=c, clock_sha256=csha, net_sha256=sha,
                key=dstr.split_model(name)[0], source_model=src, hist=kernel.hist, family='emu', runner='dstr.run_driven_h + clk.clock_schedule', rng_label=repr(label))
    run = dict(host=HOST, gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), cuda_device_order=os.environ.get('CUDA_DEVICE_ORDER'),
               device=torch.cuda.get_device_name() if DEV == 'cuda' else 'cpu', seconds_this_attempt=time.time() - t0, checkpoint_lineage=lin)
    return dict(meta=json.dumps(meta, sort_keys=True), **r), dict(meta, **run)


# ------------------------------------------------------------------------------------------------ worker

BENCH = [None]


IDLE, QUARANTINED = dstr.IDLE, dstr.QUARANTINED


def worker(cfg, out, wait=True):
    """dstr.worker's loop (frozen N13 r2c) for clock -> emu -> truth (after TRUTH_GO), with N13's GPU fault policy
    (docs/GPU_FAULT_POLICY.md): a failed job never reruns on this card; fail and done records carry the card UUID;
    a card with failures of >= jobs.quarantine_jobs distinct jobs is quarantined (dstr.quarantine_check); non-finite
    results are failures (dstr.check_finite_output, check_clock_finite). Returns 0 nothing left for this card, 75 a job
    failed (the caller restarts the process), 3 card unusable or another program computes on this card, 4 (IDLE) no job is
    ready now - e.g. N13 not locked yet, references gated - checked BEFORE any CUDA call, 5 (QUARANTINED) this card is
    quarantined, 1 FAILED present. A clock factor out of bounds is recorded (oob_file), not counted against the card.
    `wait` is kept for the interface; an idle worker always returns IDLE (the launcher restarts it)."""
    me = f'{HOST}_{os.getpid()}'; jc = cfg['jobs']; card = card_id(); out = Path(out)
    for s in ('jobs', 'done', 'fail', 'logs', 'ckpt', 'tmp', 'pred'):
        (out / s).mkdir(parents=True, exist_ok=True)
    say0 = lambda s: print(time.strftime('%F %T'), me, s, flush=True)
    order = {'clock': 0, 'emu': 1, 'truth': 2}
    while True:
        if (out / 'STOP').exists() or (out / 'DONE').exists():
            return 0
        op = [j for j in jobs(cfg) if j['stage'] in order and not is_done(out, j) and not exhausted(out, j, cfg) and card not in failed_cards(out, j) and not fatal(out, j)]
        if not op:
            return 0
        if (out / 'FAILED').exists():
            return 1
        rd = [j for j in op if ready(cfg, out, j)]
        if not rd:
            if not n13_ready(cfg, out):
                say0('N13 inputs are not validated yet (N13 lock pending): leaving the card')
            return IDLE
        q = dstr.quarantine_check(out, cfg)
        if q:
            say0(f"card {card} ({q.get('card_uuid')}) is QUARANTINED after failures of jobs {sorted(q.get('jobs', {}))}: no job claimed"); return QUARANTINED
        if jc.get('exclusive_card'):
            fp = dstr.foreign_gpu_procs()
            if fp:
                say0(f'card {card} is in use by other compute processes {fp}: no job claimed'); return 3
        try:
            gpu_preflight(cfg)
        except CardUnusable as e:
            say0(f'card unusable, no job claimed: {e}'); return 3
        for j in sorted(rd, key=lambda j: (order[j['stage']], -j['blocks'] * (2 if j.get('hist', 1) == 2 else 1), j['id'])):
            token = uuid.uuid4().hex; d = claim(out, j, me, jc['stale_s'], token)
            if d is None:
                continue
            say = lambda s, j=j: print(time.strftime('%F %T'), me, j['id'], s, flush=True)
            if is_done(out, j) or fatal(out, j) or not ready(cfg, out, j) or ((out / j['file']).exists() and adopt(out, j, say)):
                release(d, token); continue
            stop, abort = threading.Event(), threading.Event(); prog = dict(block=0, N=j['blocks'])

            def progress(k, N):
                prog.update(block=k, N=N)

            def hb():   # dstr.worker's heartbeat: dxi.beat writes hb.<token> by tmp + rename (a new file: its NAS mtime advances)
                miss = 0
                while not stop.wait(jc['heartbeat_s']):
                    try:
                        t = dstr.owner_token(d, tries=1)
                        if t is None:
                            miss += 1
                            if miss >= jc.get('owner_read_misses', 3):
                                abort.set(); return
                            continue
                        miss = 0
                        if t != token:
                            abort.set(); return
                        beat(d, token, prog)
                    except OSError:
                        pass
            threading.Thread(target=hb, daemon=True).start(); t0 = time.time()
            say(f'start on {card} (failures so far on cards {sorted(failed_cards(out, j))})')
            try:
                if j['stage'] == 'clock':
                    arrs, run = run_clock(cfg, out, j)
                elif j['stage'] == 'emu':
                    arrs, run = run_emu(cfg, out, j, token, say, progress, abort); dstr.check_finite_output(arrs, j['id'])
                else:
                    with frt.ckpt_guard(dstr, say):   # R2B-C-B02 (truth: dstr.run_job -> dxi.run_driven)
                        arrs, run = dstr.run_job(cfg, out, j, token, say, progress, abort)
                    dstr.check_finite_output(arrs, j['id'])
                run = dict(run, card_uuid=dstr.card_uuid())
                if abort.is_set():
                    say('claim lost; result not published by this attempt'); continue
                if finish(out, j, token, arrs, run, say):
                    say(f'done in {time.time() - t0:.0f} s' + (f", clock {run['clock']:.4f}" if 'clock' in run else ''))
            except Interrupted as e:
                say(f'stopped: {e}')
                continue
            except ClockOutOfBounds as e:
                _link_json(oob_file(out, j['role']), dict(e.rec, job=j['id'], recorded_by=dstr.card_tag(), t=time.time()))
                say(f'clock out of bounds (model condition, not a card fault): {e}'); continue
            except Exception:
                tb = traceback.format_exc(); say('FAILED\n' + tb); frt.isolate_failed(out, j, token, tb, say); dstr._fail(out, j, tb)   # R2B-C-B02
                return 75
            finally:
                stop.set(); release(d, token)
            break
        else:   # every ready job was claimed by another worker meanwhile
            return IDLE


# ------------------------------------------------------------------------------------------------ lock / score

def lock_code(cfg, cfg_src, with_n13=True):
    """Code and inputs the lock records: this study's files, dstr.py and the shared frozen code (h2h + h2hlib, fmodel, dxi
    and its libraries), contract 0's manifest, N13's cfg and - with_n13 - N13's LOCK.json and the N13 nets and manifests
    used (they exist only after N13's lock, so they are not part of the freeze list)."""
    code = h2h.shared_code() + [str(HERE / f) for f in ('clk.py', 'PLAN.md')] + [str(FRT_PY)] + [str(Path(cfg_src).resolve()), str(Path(dstr.__file__).resolve()), str(dstr.FMODEL_PY)]
    code += [str(x) for x in dstr.LIBS] + [str(resolve(cfg['contract']) / 'contract.json')] + ([str(resolve(cfg['n13']['cfg']))] if not cfg.get('smoke') else [])
    if with_n13:
        out = n13_out(cfg); code.append(str(out / 'LOCK.json'))
        for st, key in cfg['n13']['keys'].items():
            for k in dstr.seeds_of(cfg, st):
                code += [str(out / f'pred/models/{key}_s{k}/net.pt'), str(out / f'pred/models/{key}_s{k}/net.manifest.json')]
    return sorted(set(code))


def stage_lock(cfg, out, cfg_path, cfg_src):
    """One lock for every prediction: clock files, clocked rollouts and the imported N13 rollouts."""
    J = jobs(cfg); req = [j['file'] for j in J if j['stage'] != 'truth']
    clocks = {}
    for st in cfg['structures']:
        for k in dstr.seeds_of(cfg, st):
            clocks[f'{st}_s{k}'] = read_clock(cfg, out, f'{st}_s{k}')[0]
    note = json.dumps(dict(plan=cfg['plan'], plan_sha256=lock.sha256(HERE / 'PLAN.md'), clock=clocks, n13_lock_sha256=lock.sha256(n13_out(cfg) / 'LOCK.json')))
    d, rec = lock.create(out / 'LOCK.json', out, ['pred/**'], lock_code(cfg, cfg_src), cfg_path, ['truth/**'], note=note, task_ledger=Path(out).parent / 'LOCK_LEDGER_GLOBAL.txt', required=req)
    print('LOCKED', rec['created_utc'], d, len(rec['predictions']), 'files', flush=True)


def stage_score(cfg, out):
    out = Path(out); v = lock.verify(out / 'LOCK.json', out); tmf = lock.verify_truth_manifest(out, v['lock_sha256'])
    if not v['ok'] or not tmf['ok']:
        raise RuntimeError(f'integrity failed: lock {json.dumps(v)[:800]} truth manifest {tmf}')
    Lk = lock.Locked(out / 'LOCK.json', out)
    res = dict(plan=cfg['plan'], lock=v, truth_manifest=tmf, binding=dict(lock_sha256=v['lock_sha256'], truth_manifest_sha256=tmf['manifest_sha256'], scorer_sha256=lock.sha256(HERE / 'clk.py'),
               dstr_sha256=lock.sha256(dstr.__file__), plan_sha256=lock.sha256(HERE / 'PLAN.md')), nboot=cfg['nboot'], seeds={k: dstr.seeds_of(cfg, k) for k in dstr.keys(cfg)}, final_model_applied=cfg.get('final_model_applied', []), P={})
    for r in cfg['periods']:
        t0 = time.time(); res['P'][str(r['P'])] = dstr.score_P(cfg, r['P'], Lk, out); print(f"scored P={r['P']} in {time.time() - t0:.0f} s", flush=True)
    res['clock'] = {f'{st}_s{k}': clock_summary(Lk.npz(f'pred/clock_{st}_s{k}.npz'), cfg['clock']) for st in cfg['structures'] for k in dstr.seeds_of(cfg, st)}
    res['clock_by_structure'] = {}
    for st in cfg['structures']:
        sd = dstr.seeds_of(cfg, st); lc = [np.log(res['clock'][f'{st}_s{k}']['c']) for k in sd]; t = dstr.t_interval(lc)
        res['clock_by_structure'][st] = dict(log_c=t, c_geomean=float(np.exp(t['mean'])), c_ci95=[float(np.exp(x)) for x in t['ci95']] if t['ci95'] else None,
                                             c=[res['clock'][f'{st}_s{k}']['c'] for k in sd],
                                             sensitivity={v: dstr.t_interval([np.log(res['clock'][f'{st}_s{k}']['sensitivity'][v]) if res['clock'][f'{st}_s{k}']['sensitivity'][v] else None for k in sd])
                                                          for v in SENS},
                                             quench_gain={L: dstr.t_interval([res['clock'][f'{st}_s{k}']['quench'][L]['rms_log_c'] - res['clock'][f'{st}_s{k}']['quench'][L]['rms_log_c1'] for k in sd])
                                                          for L in res['clock'][f'{st}_s{sd[0]}']['quench']})
    cs = lambda a, b: dstr.common_seeds(cfg, [a, b])
    res['clock_paired'] = {f'{b}_minus_{a}': dict(abs_log_c=dstr.t_interval([abs(np.log(res['clock'][f'{b}_s{k}']['c'])) - abs(np.log(res['clock'][f'{a}_s{k}']['c'])) for k in cs(a, b)]),
                                                  log_c=dstr.t_interval([np.log(res['clock'][f'{b}_s{k}']['c']) - np.log(res['clock'][f'{a}_s{k}']['c']) for k in cs(a, b)]))
                           for a, b in cfg['clock'].get('pairs', [])}
    res['reading'] = reading(cfg, res)
    (out / 'score.json').write_text(json.dumps(res, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)))
    (out / 'score.md').write_text(report(res, cfg)); print('score ok', flush=True)
    return res


def _sign(t):
    """'below 0' / 'above 0' / 'includes 0' of a seed-level t interval dict (None if there is no interval)."""
    if not t or not t.get('ci95'):
        return None
    return 'below 0' if t['ci95'][1] < 0 else 'above 0' if t['ci95'][0] > 0 else 'includes 0'


READINGS = ('steady_state', 'all_units')


def reading(cfg, res):
    """The numbers the question is read from, per period and metric, for every cfg `decomposition` entry (raw = H2 - H1,
    clocked = H2-clk - H1-clk, h1_clock = H1-clk - H1, h2_clock = H2-clk - H2, interaction = clocked - raw), in two readings
    of dstr.contrast: 'steady_state' (PRIMARY: only the seeds whose units are all both-sides eligible - reference AND model
    periodic-stationary, studies/driven_addons/eligibility.py via dstr.unit_eligibility) and 'all_units' (every seed;
    a finite-time-window diagnostic where some unit is not eligible). Per entry: seed mean, seed-level t interval and its
    position relative to 0, n seeds, and - only when the raw interval excludes 0 - share_removed = 1 - clocked / raw.
    Statements of fact only; no pass / fail."""
    o = {rd: {} for rd in READINGS}
    for rd in READINGS:
        for dn, dc in cfg.get('decomposition', {}).items():
            o[rd][dn] = {}
            for Ps, rp in res['P'].items():
                for X in cfg['contrasts']['metrics']:
                    q = {}
                    for role, cn in dc.items():
                        m = rp['contrasts'][cn][X].get(rd) or {}; t = m.get('seed_t')
                        q[role] = dict(contrast=cn, mean=t and t['point'], ci95=t and t['ci95'], df=t and t['df'], position=_sign(t), n_seeds=m.get('n_seeds', 0),
                                       boot_ci95=(m.get('boot') or {}).get('ci95'), signs_agree=m.get('sign_consistent'))
                    raw, clk_ = q.get('raw', {}), q.get('clocked', {})
                    q['share_removed'] = float(1 - clk_['mean'] / raw['mean']) if raw.get('position') in ('below 0', 'above 0') and clk_.get('mean') is not None else None
                    o[rd][dn][f'P{Ps}|{X}'] = q
    return o


def report(res, cfg):
    _c, _n, _ti = dstr._c, dstr._n, dstr._ti
    L = [f"# E5 clock_rescale score ({res['plan']})", '', f"final model(s) added: {res.get('final_model_applied') or 'none'}", '', f"lock {res['binding']['lock_sha256'][:16]}, truth manifest {res['binding']['truth_manifest_sha256'][:16]}, nboot {res['nboot']}", '',
         f'{EM}: phase-curve E^log on window-mean phase curves (N8/N9/N11/N13 definition). Clock factor c: one emulator step = c x {TAU} sweeps; c < 1 = the emulator is slow.', '',
         '## Clock factors (contract 0 only)', '', '| model | c (applied) | 95% (chain bootstrap) | cells | SD of per-cell log ratio | c by size | quench RMS log error, c = 1 -> c | recorded: critical only, L = 24 only, quench collapse | corr(log tau ratio, log static m2 ratio) |', '|---|---|---|---|---|---|---|---|---|']
    for n, c in res['clock'].items():
        L.append(f"| {n} | {c['c']:.4f} | {'-' if not c['ci95'] else '[%.4f, %.4f]' % tuple(c['ci95'])} | {c['n_cells']}/{c['n_cells_total']} | {_n(c['cell_log_sd'])} | "
                 + ', '.join(f'L{k} {_n(v)}' for k, v in c['c_by_L'].items()) + ' | ' + '; '.join(f"L{k}: {v['rms_log_c1']:.4f} -> {v['rms_log_c']:.4f}" for k, v in c['quench'].items()) + ' | ' + ', '.join(_n(c['sensitivity'][v]) for v in SENS) + ' | ' + (_n((c.get('static') or {}).get('corr_log_tau_ratio_vs_log_m2_ratio'), 2)) + ' |')
    L += ['', '| structure | geometric-mean c [95% t over seeds] | per seed | recorded sensitivities, geometric mean: critical only, L = 24 only, quench collapse |', '|---|---|---|---|']
    for st, v in res['clock_by_structure'].items():
        sn = ', '.join('-' if v['sensitivity'][x]['mean'] is None else '%.4f' % np.exp(v['sensitivity'][x]['mean']) for x in SENS)
        L.append(f"| {st} | {v['c_geomean']:.4f}" + (' [%.4f, %.4f]' % tuple(v['c_ci95']) if v['c_ci95'] else '') + f" | {', '.join('%.4f' % x for x in v['c'])} | {sn} |")
    for n, v in res['clock_paired'].items():
        L += ['', f"{n}: paired difference of |log c| {_ti(v['abs_log_c'], 4)}; of log c {_ti(v['log_c'], 4)}"]
    L.append('')
    for rd_, D in res['reading'].items():
        for dn, d in D.items():
            L += [f"## Decomposition {dn}, " + ('STEADY STATE: both-sides eligible seeds (primary)' if rd_ == 'steady_state' else 'all units: includes finite-window units (diagnostic)'),
                  '', 'seed mean [95% t] (position of the interval, n seeds)', '', '| P, metric | raw H2 - H1 | clocked H2c - H1c | H1c - H1 | H2c - H2 | interaction | share removed |', '|---|---|---|---|---|---|---|']
            for k, q in d.items():
                cell = lambda r: '-' if r not in q or q[r]['mean'] is None else f"{q[r]['mean']:.3f}" + (' [%.3f, %.3f]' % tuple(q[r]['ci95']) if q[r]['ci95'] else '') + f" ({q[r]['position']}, n {q[r]['n_seeds']})"
                L.append(f"| {k} | {cell('raw')} | {cell('clocked')} | {cell('h1_clock')} | {cell('h2_clock')} | {cell('interaction')} | {'-' if q['share_removed'] is None else '%.2f' % q['share_removed']} |")
            L.append('')
    for Ps, o in res['P'].items():
        L += [f'## P = {Ps} (L = {cfg["L"]})', '', f"reference: window-mean m2 {_c(o['truth']['m2w'], 4)}, loop area {_c(o['truth']['A'], 5)}, periodic stationarity {o['truth']['stationarity']['passed']}", '',
              f'| unit | r (signed) | abs r | {EM} | window-mean m2 ratio | model stationary | class (both sides) |', '|---|---|---|---|---|---|---|']
        L += [f"| {n} | {_c(u['r'])} | {_c(u['abs_r'])} | {_c(u[EM])} | {_c(u['m2_ratio'])} | {u['stationarity']['passed']} | {u.get('class')} |" for n, u in o['units'].items()]
        L += ['', '| contrast | metric | seeds | STEADY STATE: n seeds, seed mean bootstrap 95%, seed-level t 95% (df) | all units: seed mean bootstrap 95%, t 95% (df), class | signs agree (all) |', '|---|---|---|---|---|---|']
        f_ = lambda m: '-' if not m else f"n {m['n_seeds']}, {_c(m['boot'])}, " + (_c(m['seed_t']) + f" (df {m['seed_t']['df']})" if m.get('seed_t') else '-')
        for cn, c in o['contrasts'].items():
            for X in cfg['contrasts']['metrics']:
                a = c[X].get('all_units')
                L.append(f"| {cn}{' (primary)' if c['family'] == 'primary' else ''}: {c['text']} | {X} | {c['seeds']} | {f_(c[X].get('steady_state'))} | {f_(a)}{', ' + str(a.get('class')) if a else ''} | {a and a.get('sign_consistent')} |")
        L.append('')
    return '\n'.join(L) + '\n'


# ------------------------------------------------------------------------------------------------ driver / status

GROUPS = ('clock', 'import', 'emu', 'truth')


def slow_cards(cfg, out, J=None, factor=3.0):
    """m13 (GPU fault policy item 3): warnings, not failures. Done records of the same kind of job (stage, key, period) are
    compared; a record whose seconds_this_attempt exceed `factor` x the median of its group (>= 3 records) is listed with
    its card UUID (driver log, STATUS.json)."""
    G = {}
    for j in J or jobs(cfg):
        if j['stage'] not in ('clock', 'emu', 'truth'):
            continue
        r = done_rec(out, j)
        if r and isinstance(r.get('seconds_this_attempt'), (int, float)):
            key = (j['stage'], dstr.split_model(j['role'])[0] if j['stage'] != 'truth' else 'truth', j.get('P'))
            G.setdefault(key, []).append((j['id'], r['seconds_this_attempt'], r.get('card_uuid') or r.get('card')))
    res = []
    for key, rows in G.items():
        if len(rows) >= 3:
            med = float(np.median([x[1] for x in rows]))
            res += [dict(job=u, seconds=round(sec), median=round(med), card=c) for u, sec, c in rows if med > 0 and sec > factor * med]
    return res


def status(cfg, out, stage, extra=None):
    J = jobs(cfg); st = {}
    for s in GROUPS:
        js = [j for j in J if j['stage'] == s]
        st[s] = dict(done=sum(is_done(out, j) for j in js), total=len(js), failed=[j['id'] for j in js if exhausted(out, j, cfg)])
    cf = sorted(p.name for p in (out / 'conflict').glob('*.json')) if (out / 'conflict').exists() else []
    s = dict(stage=stage, jobs=st, jobs_done=sum(v['done'] for v in st.values()), jobs_total=len(J), conflicts=dict(n=len(cf), fatal=[c for c in cf if '.FATAL.' in c]),
             n13_locked=n13_lock_trusted(cfg), n13_inputs_ok=n13_ready(cfg, out), slow_cards=slow_cards(cfg, out, J), host=HOST, pid=os.getpid(), updated_utc=time.strftime('%F %T', time.gmtime()), updated_epoch=time.time(), **(extra or {}))
    _put_json(Path(out) / 'STATUS.json', s); return st


def advance(cfg, out, cfg_path, cfg_src):
    """One driver step (no waiting): N13 locked? -> import the unclocked rollouts -> clock and clocked rollouts done ->
    lock -> truth gate -> truth manifest -> score -> DONE. Returns 'wait_n13' | 'jobs' | 'truth' | 'done'."""
    out = Path(out); st = status(cfg, out, 'advance'); J = jobs(cfg)
    if fatal(out):
        raise RuntimeError(f'FATAL conflicts: {[p.name for p in fatal(out)]}')
    bad = [x for g in GROUPS for x in st[g]['failed']]
    if bad:
        raise RuntimeError(f'jobs failed on more than {cfg["jobs"]["retries"]} distinct cards: {bad}')
    oob = sorted(p.name for p in out.glob('CLOCK_OUT_OF_BOUNDS_*.json'))
    if oob:
        raise RuntimeError(f'clock factor out of bounds (author decision needed; no clamp): {oob}')
    validate_n13(cfg, out)   # M3: once, on the CPU, when N13's lock is complete (ledger); errors stop the study, never a card
    if not n13_ready(cfg, out):
        return 'wait_n13'
    if not (out / 'LOCK.json').exists():
        import_n13(cfg, out)
        pre = [j for j in J if j['stage'] != 'truth']
        if not all(is_done(out, j) for j in pre):
            return 'jobs'
        for j in pre:
            if lock.sha256(out / j['file']) != done_rec(out, j)['sha256']:
                raise RuntimeError(f"{j['id']}: file differs from its done record")
        status(cfg, out, 'lock'); stage_lock(cfg, out, cfg_path, cfg_src)
    truth_go(out)
    if not all(is_done(out, j) for j in J if j['stage'] == 'truth'):
        return 'truth'
    if not (out / 'truth' / 'TRUTH_MANIFEST.json').exists():
        _, d = truth_tag(out); lock.write_truth_manifest(out, [j['file'] for j in J if j['stage'] == 'truth'], d)
    status(cfg, out, 'score'); stage_score(cfg, out); (out / 'DONE').write_text(time.strftime('%F %T') + '\n'); status(cfg, out, 'done')
    for f in (out / 'ckpt').glob('*'):
        f.unlink()
    return 'done'


def driver(cfg, out, cfg_path, cfg_src, poll=60):
    """ONE driver per study (R2B-C-B01): host pinned by OUT/DRIVER_HOST (complete-content exclusive link), a host-local
    fcntl.flock keyed by the OUT path held for the whole driver lifetime. Returns 1 when refused."""
    out = Path(out)
    if (out / 'DONE').exists():
        print('DONE already present'); return 0
    try:
        with frt.unique_driver(out):   # R2B-C-B01: host pin + host-local flock held for the WHOLE driver
            return _driver_body(cfg, out, cfg_path, cfg_src, poll)
    except (BlockingIOError, RuntimeError) as e:
        if isinstance(e, RuntimeError) and 'driver host' not in str(e):
            raise
        print(time.strftime('%F %T'), 'refusing to start a second driver:', 'another driver of this OUT runs on this host' if isinstance(e, BlockingIOError) else e, flush=True)
        return 1


def _driver_body(cfg, out, cfg_path, cfg_src, poll):
    if (out / 'FAILED').exists():
        os.replace(out / 'FAILED', out / f'FAILED.prev.{int(time.time())}')
    last = None; warned = set()
    try:
        while True:
            for w in (_read_json(out / 'STATUS.json') or {}).get('slow_cards', []):
                if w['job'] not in warned:
                    warned.add(w['job']); print(time.strftime('%F %T'), 'WARNING slow card (> 3 x median of its job group):', w, flush=True)
            s = advance(cfg, out, cfg_path, cfg_src)
            if s != last:
                print(time.strftime('%F %T'), 'driver state:', s, flush=True); last = s
            if s == 'done':
                return 0
            if (out / 'STOP').exists():
                raise RuntimeError('STOP file present')
            time.sleep(poll)
    except Exception:
        tb = traceback.format_exc(); (out / 'FAILED').write_text(tb); print(tb, flush=True)
        try:
            status(cfg, out, 'failed', dict(reason=tb.strip().splitlines()[-1]))
        except Exception:
            pass
        return 1


def statuscheck(cfg, out):
    """0 DONE or fresh STATUS; 2 FAILED; 1 stale/unreadable STATUS."""
    out = Path(out)
    if (out / 'DONE').exists():
        print('DONE'); return 0
    s = _read_json(out / 'STATUS.json')
    if (out / 'FAILED').exists() or (s or {}).get('stage') == 'failed':
        print('FAILED'); return 2
    if not s:
        print('no readable STATUS.json'); return 1
    age = time.time() - s['updated_epoch']; ok = age <= cfg['jobs']['status_stale_s']
    print(f"STATUS {'ok' if ok else 'STALE'}: stage {s['stage']}, updated {age:.0f} s ago, {s['jobs_done']}/{s['jobs_total']} jobs, {json.dumps(s['jobs'])}, "
          f"conflicts {s['conflicts']['n']}, N13 locked {s['n13_locked']}, N13 inputs validated {s.get('n13_inputs_ok')}"
          + (f", SLOW-CARD WARNINGS {s['slow_cards']}" if s.get('slow_cards') else ''))
    return 0 if ok else 1


# ------------------------------------------------------------------------------------------------ cost / freeze

def estimate(cfg, b, c_guess=None):
    """GPU hours from the N13 benchmark rates (drive_structure/OUT_bench/bench.json), converted, not measured: a clocked
    rollout takes (nominal blocks) / c steps; c is unknown before the run (c_guess per hist: default 0.9 for H1 - the
    tau_int ratio 1.08-1.14 of the observables pilot - and 1.0 for H2). clock jobs: an allowance of 0.1 h each."""
    c_guess = c_guess or {1: 0.9, 2: 1.0}; o = dict(by_stage={}, by_key={}); n13 = cfg['n13']['keys']
    for j in jobs(cfg):
        if j['stage'] == 'import':
            continue
        if j['stage'] == 'clock':
            h = 0.1
        elif j['stage'] == 'truth':
            h = (j['blocks'] * b['truth']['s_per_block'] + j['nrec'] * b['truth']['s_per_record']) / 3600
        else:
            key = dstr.split_model(j['role'])[0]; st = dstr.struct_key(cfg, key); r = b['structs'].get(n13[st]) or b['structs'][st]
            h = (j['blocks'] / c_guess[j['hist']] * r['s_per_block'] + j['nrec'] * r['s_per_record']) / 3600; o['by_key'][key] = o['by_key'].get(key, 0) + h
        o['by_stage'][j['stage']] = o['by_stage'].get(j['stage'], 0) + h
    o['total'] = sum(o['by_stage'].values()); o['c_guess'] = {str(k): v for k, v in c_guess.items()}; return o


def freeze_list(cfg_path):
    """Every file the freeze manifest must list: this study's files and everything lock_code locks except the N13 outputs
    (which do not exist before N13 has run; they are verified against the N13 lock at run time), relative to P3."""
    cfg = json.loads(Path(cfg_path).read_text()); own = [HERE / f for f in ('PLAN.md', 'cfg.json', 'run_clk.sh', 'clk.py', 'tests_clk.py', 'gpu_checks.sh')] + [FRT_PY]
    return sorted({os.path.relpath(Path(p).resolve(), P3) for p in lock_code(cfg, HERE / 'cfg.json', with_n13=False) + [str(x) for x in own]})


def freeze_check(manifest, cfg_path):
    """Launcher gate: the manifest lists every file of freeze_list with its current sha256 (warning only if not); the cfg is a production cfg
    (no smoke flag, busy-card guard on) that passes cfg_check."""
    m = json.loads(Path(manifest).read_text())['files']; miss = sorted(set(freeze_list(cfg_path)) - set(m))
    if miss:      # code / config hashes are not pinned in the released code: a mismatch is reported, not fatal
        warnings.warn(f'freeze manifest does not list {len(miss)} locked files, e.g. {miss[:5]}')
    bad = [f for f, h in m.items() if not (P3 / f).is_file() or lock.sha256(P3 / f) != h]
    if bad:
        warnings.warn(f'files differ from the freeze manifest: {bad[:8]}')
    cfg = json.loads(Path(cfg_path).read_text())
    if 'smoke' in cfg or cfg['jobs'].get('exclusive_card') is not True:
        raise RuntimeError('cfg is a smoke cfg or jobs.exclusive_card is not true')
    cfg_check(expand(cfg))
    return len(m)


# ------------------------------------------------------------------------------------------------ main

def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('stage'); ap.add_argument('--cfg', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(argv); out = Path(a.out).resolve()
    if a.stage == 'freezelist':
        print('\n'.join(freeze_list(a.cfg))); return 0
    if a.stage == 'freeze':       # writes the manifest to --out (refuses to overwrite); run only after the audit
        files = {f: lock.sha256(P3 / f) for f in freeze_list(a.cfg)}
        with open(out, 'x') as f:
            json.dump(dict(study='E5 clock_rescale', created_utc=time.strftime('%F %T', time.gmtime()), files=files), f, indent=1)
        print('wrote', out, len(files), 'files'); return 0
    bp = NEXT / 'drive_structure' / 'OUT_bench' / 'bench.json'; BENCH[0] = json.loads(bp.read_text()) if bp.exists() else None
    if a.stage == 'plan':         # job list and cost estimate; writes nothing
        cfg = expand(json.loads(Path(a.cfg).read_text())); cfg_check(cfg)
        for j in jobs(cfg):
            print(j['id'], j['stage'], j.get('blocks'), j.get('deps'))
        if BENCH[0]:
            e = estimate(cfg, BENCH[0]); print(json.dumps({k: ({a_: round(b_, 1) if isinstance(b_, float) else b_ for a_, b_ in v.items()} if isinstance(v, dict) else round(v, 1)) for k, v in e.items()}, indent=1))
        return 0
    cfg, cp = dstr.effective_cfg(a.cfg, out); cfg = expand(cfg); cfg_check(cfg)
    if a.stage == 'worker':
        return worker(cfg, out)
    if a.stage == 'driver':
        return driver(cfg, out, cp, a.cfg)
    if a.stage == 'advance':
        print(advance(cfg, out, cp, a.cfg)); return 0
    if a.stage == 'score':
        stage_score(cfg, out); return 0
    if a.stage == 'statuscheck':
        return statuscheck(cfg, out)
    if a.stage == 'status':
        print(json.dumps(status(cfg, out, 'manual'), indent=1)); return 0
    raise SystemExit(f'unknown stage {a.stage}')


if __name__ == '__main__':
    sys.exit(main())
