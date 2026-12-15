"""Plotting helpers for two candidate figures (N14 why_spatial). Not run on the full data until the analysis is final.

  fig_ratio_vs_R : I_model(R) / I_ref(R) vs R (micro units) for the emulator family, one panel per L (128, 256),
                   one line per period (sequential single hue, light = short period), seed mean,
                   bars = seed-pooled interval mean +- t_df sqrt(sd^2/n + se_ref^2) INCLUDING the shared reference noise
                   (seed_spread; r2b, internal audit N14-3), or the half-split interval when one seed; grey band = reference floor;
                   dotted R = 12 (axis-direction maximum minimum-image distance on the L = 24 torus), dashed R = 24.
  fig_conn       : (I_conn,model(R) - I_conn,ref(R)) / I_ref,L vs R, same layout (connected-correlation integral, signed
                   difference); bars as fig_ratio_vs_R (seed-pooled, shared reference noise included); x where the reference
                   I_conn is not distinguished from 0.
  fig_IL_vs_L    : reference L^2<m^2> vs L (log-log, 95% bootstrap bars) per period, emulator points at 128/256
                   (open markers, seed-offset), one panel per study; x = stationarity not established / unknown.
  fig_phase      : diagnostic, per-bin log ratio vs the mean phase of the bin records.
Usage: python wsp_plot.py SPAT_OUT/why_spatial.json --fig ratio|conn|size|phase [--study driven_xi_long/OUT ...] [--agg window]
       [--family emu] --out fig.pdf
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

R_LIST = (4, 8, 12, 16, 24, 32, 64)
TRAIN_L = 24
INK, MUTED, GRID = '#1f2328', '#6e7781', '#d0d7de'


def _colors(Ps):
    cm = plt.get_cmap('Blues'); Ps = sorted(Ps)
    return {P: cm(0.8 if len(Ps) == 1 else 0.35 + 0.6 * i / (len(Ps) - 1)) for i, P in enumerate(Ps)}


def _style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK); ax.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)


def _spread(res, study, P, L, family):
    return next((e for e in res.get('seed_spread', []) if (e['study'], e['P'], e['L'], e['family']) == (study, P, L, family)), None)


def ratio_series(res, studies, L, family, agg):
    """{(study, P): (R [n], mean ratio [n], lo [n], hi [n], n_seeds, floor_ref [n], n_nonstationary)} for one L.
    Bars: seed-pooled interval of seed_spread (n > 1; includes the shared reference noise, which a seed range does not)
    or the half-split interval (one seed). floor_ref: reference half-split floor (log)."""
    G = {}
    for c in res['comparisons']:
        if c['L'] == L and c['family'] == family and c['spectral'] and (not studies or c['study'] in studies):
            G.setdefault((c['study'], c['P']), []).append(c)
    out = {}
    nan = lambda x: np.nan if x is None else x
    for k, cs in sorted(G.items()):
        R = [R for R in R_LIST if R <= L / math.sqrt(2) + 1e-9]
        E = [[c['spectral'][f'I_R{R}']['aggs'][agg] for R in R] for c in cs]
        lr = np.array([[nan(e['log_ratio']) for e in row] for row in E])
        if len(cs) > 1:
            pl = [((_spread(res, k[0], k[1], L, family) or {}).get('q', {}).get(f'I_R{R}', {}) or {}).get(agg) or {} for R in R]
            lo = np.array([nan((p_.get('pooled') or {}).get('lo')) for p_ in pl]); hi = np.array([nan((p_.get('pooled') or {}).get('hi')) for p_ in pl])
        else:
            lo, hi = np.array([nan(e['lo']) for e in E[0]]), np.array([nan(e['hi']) for e in E[0]])
        fl = np.array([nan(e.get('floor_ref')) for e in E[0]])
        out[k] = (np.array(R), np.exp(np.nanmean(lr, 0)), np.exp(lo), np.exp(hi), len(cs), fl, sum(c['label_flag'] is not None for c in cs))
    return out


def fig_ratio_vs_R(res, out, studies=None, Ls=(128, 256), family='emu', agg='window'):
    """Grey band: exp(+-RMS over periods of the reference half-split floor) per R. Dotted line R = 12 (axis-direction
    maximum minimum-image distance on the L = 24 training torus: the disk touches the periodic boundary; the largest
    minimum-image distance is 24/sqrt2 = 16.97), dashed R = 24 (training size). Open markers: a period with a
    non-stationary unit."""
    fig, axs = plt.subplots(1, len(Ls), figsize=(3.4 * len(Ls), 3.0), sharey=True, squeeze=False); axs = axs[0]
    allP = sorted({c['P'] for c in res['comparisons'] if c['family'] == family and (not studies or c['study'] in studies)}); col = _colors(allP)
    multi = len({c['study'] for c in res['comparisons'] if not studies or c['study'] in studies}) > 1
    for ax, L in zip(axs, Ls):
        _style(ax); ax.axhline(1, color=MUTED, lw=1); ax.axvline(TRAIN_L, color=MUTED, lw=1, ls='--'); ax.axvline(12, color=MUTED, lw=1, ls=':')
        S = ratio_series(res, studies, L, family, agg)
        if S:
            Rb = max((v[0] for v in S.values()), key=len); F = np.full((len(S), len(Rb)), np.nan)
            for i, v in enumerate(S.values()):
                F[i, :len(v[5])] = v[5]
            with np.errstate(all='ignore'):
                fr = np.sqrt(np.nanmean(F ** 2, 0))
            ax.fill_between(Rb, np.exp(-fr), np.exp(fr), color=GRID, alpha=0.6, lw=0, label='reference floor')
        for (st, P), (R, m, lo, hi, n, fl, nflag) in S.items():
            lab = f'P = {P}' + (f' ({res["meta"]["studies"][st]["label"]})' if multi else '') + (' (†)' if nflag else '')
            ax.errorbar(R, m, yerr=[m - lo, hi - m], color=col[P], lw=2, marker='o', ms=4, capsize=0, elinewidth=1, label=lab,
                        mfc='white' if nflag else col[P])
        ax.set_xscale('log'); ax.set_xticks(R_LIST); ax.set_xticklabels([str(r) for r in R_LIST]); ax.minorticks_off()
        ax.set_xlabel('R (lattice units)', color=INK); ax.set_title(f'L = {L}', color=INK, fontsize=10)
    axs[0].set_ylabel(r'$I_{\rm model}(R)\,/\,I_{\rm ref}(R)$', color=INK)
    axs[-1].plot([], [], color=MUTED, lw=1, label='bars: seed-pooled, incl. shared ref. noise')
    axs[-1].legend(frameon=False, fontsize=7, loc='best')
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def conn_series(res, studies, L, family, agg):
    """{(study, P): (R, mean diff_frac, lo, hi, n_seeds, ref_near_zero [n], n_nonstationary)} for I_conn at one L. Bars:
    seed-pooled interval including the shared reference noise (n > 1) or the half-split interval (one seed). R with a
    complete disk (I_conn = 0) are left out."""
    G = {}
    for c in res['comparisons']:
        if c['L'] == L and c['family'] == family and c.get('connected') and (not studies or c['study'] in studies):
            G.setdefault((c['study'], c['P']), []).append(c)
    out = {}; nan = lambda x: np.nan if x is None else x
    for k, cs in sorted(G.items()):
        R = [R for R in R_LIST if not cs[0]['connected'][f'Ic_R{R}'][agg].get('complete')]
        E = [[c['connected'][f'Ic_R{R}'][agg] for R in R] for c in cs]
        v = np.array([[nan(e['diff_frac_of_IL']) for e in row] for row in E])
        if len(cs) > 1:
            pl = [(((_spread(res, k[0], k[1], L, family) or {}).get('connected', {}).get(f'Ic_R{R}') or {}).get(agg) or {}).get('pooled') or {} for R in R]
            lo, hi = np.array([nan(p_.get('lo')) for p_ in pl]), np.array([nan(p_.get('hi')) for p_ in pl])
        else:
            lo, hi = np.array([nan(e['frac_lo']) for e in E[0]]), np.array([nan(e['frac_hi']) for e in E[0]])
        out[k] = (np.array(R), np.nanmean(v, 0), lo, hi, len(cs), np.array([bool(e['ref_near_zero']) for e in E[0]]),
                  sum(c['label_flag'] is not None for c in cs))
    return out


def fig_conn(res, out, studies=None, Ls=(128, 256), family='emu', agg='window'):
    """Signed difference of the connected-correlation integral as a fraction of the reference I_L. Dotted R = 12
    (axis-direction maximum minimum-image distance on the L = 24 torus), dashed R = 24 (training size). x: R where the
    reference I_conn is not distinguished from 0 (|I_conn,ref| <= 2 |A - B|)."""
    fig, axs = plt.subplots(1, len(Ls), figsize=(3.4 * len(Ls), 3.0), sharey=True, squeeze=False); axs = axs[0]
    allP = sorted({c['P'] for c in res['comparisons'] if c['family'] == family and (not studies or c['study'] in studies)}); col = _colors(allP)
    multi = len({c['study'] for c in res['comparisons'] if not studies or c['study'] in studies}) > 1
    for ax, L in zip(axs, Ls):
        _style(ax); ax.axhline(0, color=MUTED, lw=1); ax.axvline(TRAIN_L, color=MUTED, lw=1, ls='--'); ax.axvline(12, color=MUTED, lw=1, ls=':')
        for (st, P), (R, m, lo, hi, n, nz, nflag) in conn_series(res, studies, L, family, agg).items():
            lab = f'P = {P}' + (f' ({res["meta"]["studies"][st]["label"]})' if multi else '') + (' (†)' if nflag else '')
            ax.errorbar(R, m, yerr=[m - lo, hi - m], color=col[P], lw=2, marker='o', ms=4, capsize=0, elinewidth=1, label=lab,
                        mfc='white' if nflag else col[P])
            if nz.any():
                ax.plot(R[nz], m[nz], 'x', color=INK, ms=7, mew=1.2)
        ax.set_xscale('log'); ax.set_xticks(R_LIST); ax.set_xticklabels([str(r) for r in R_LIST]); ax.minorticks_off()
        ax.set_xlabel('R (lattice units)', color=INK); ax.set_title(f'L = {L}', color=INK, fontsize=10)
    axs[0].set_ylabel(r'$[I^{\rm conn}_{\rm model}(R) - I^{\rm conn}_{\rm ref}(R)]\,/\,I_{{\rm ref},L}$', color=INK)
    axs[-1].legend(frameon=False, fontsize=7, loc='best')
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_phase(res, out, study, P, L, q='I_R24', family='emu'):
    """Diagnostic: per-bin log ratio of q vs the mean phase of the bin's reference records (heating/cooling shaded
    boundaries at 0.25 / 0.75), one line per model seed. Bars: spectral q = the bin's conservative half-split interval
    (+- 12.71 se_pair); per-chain q (e.g. I_Lm) = simultaneous bootstrap band (crit x se)."""
    rk = f'{study}|truth|P{P}|L{L}'; ph = res['runs'][rk]['phase_mean']; x = np.array([ph[f'b{b:02d}'] for b in range(20)])
    fig, ax = plt.subplots(figsize=(3.6, 2.8)); _style(ax); ax.axhline(0, color=MUTED, lw=1)
    for v in (0.25, 0.75):
        ax.axvline(v, color=MUTED, lw=1, ls=':')
    cs = [c for c in res['comparisons'] if c['study'] == study and c['P'] == P and c['L'] == L and c['family'] == family and c['bins']]
    col = _colors([c['seed'] for c in cs])
    for c in cs:
        pc = q in c.get('bins_perchain', {}); b = c['bins_perchain'][q] if pc else c['bins'][q]
        y = np.array([np.nan if v is None else v for v in b['log_ratio']]); s = np.array([np.nan if v is None else v for v in b['se']])
        k = (b['crit'] or np.nan) if pc else res['meta']['t_cons']
        ax.errorbar(x, y, yerr=k * s, color=col[c['seed']], lw=1.5, marker='o', ms=3, elinewidth=0.8, label=c['role'])
    ax.set_xlabel('phase (mean of bin records)', color=INK); ax.set_ylabel(f'log ratio {q}', color=INK); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def fig_IL_vs_L(res, out, studies=None, family='emu', agg='window'):
    SD = [e for e in res['size_dependence'] if not studies or e['study'] in studies]
    sts = sorted({e['study'] for e in SD})
    fig, axs = plt.subplots(1, len(sts), figsize=(3.4 * len(sts), 3.0), sharey=True, squeeze=False); axs = axs[0]
    for ax, st in zip(axs, sts):
        _style(ax); E = [e for e in SD if e['study'] == st]; col = _colors([e['P'] for e in E])
        for e in sorted(E, key=lambda e: e['P']):
            Ls = np.array([r['L'] for r in e['reference']]); c = [r['I_L'][agg] for r in e['reference']]
            y = np.array([x['point'] or np.nan for x in c]); lo = np.array([x['lo'] if x['lo'] is not None else np.nan for x in c])
            hi = np.array([x['hi'] if x['hi'] is not None else np.nan for x in c])
            ax.errorbar(Ls, y, yerr=[y - lo, hi - y], color=col[e['P']], lw=2, marker='o', ms=4, elinewidth=1, label=f"P = {e['P']}")
            fl = np.array([r.get('flag') is not None for r in e['reference']])
            if fl.any():   # stationarity not established / unknown
                ax.plot(Ls[fl], y[fl], 'x', color=INK, ms=7, mew=1.2)
            M = [m for m in e['models'] if m['family'] == family]
            for i, m in enumerate(M):
                x = m['I_L'][agg]
                if x['point'] is None:
                    continue
                xx = m['L'] * (1 + 0.04 * (i % 3 - 1))
                ax.errorbar([xx], [x['point']], yerr=[[x['point'] - (x['lo'] or x['point'])], [(x['hi'] or x['point']) - x['point']]],
                            color=col[e['P']], marker='o', mfc='white', ms=7, mew=1.5, lw=0, elinewidth=1)
                if m.get('flag'):
                    ax.plot([xx], [x['point']], 'x', color=INK, ms=7, mew=1.2)
        ax.set_xscale('log', base=2); ax.set_yscale('log'); ax.set_xlabel('L', color=INK)
        Lt = sorted({r['L'] for e in E for r in e['reference']}); ax.set_xticks(Lt); ax.set_xticklabels([str(x) for x in Lt]); ax.minorticks_off()
        ax.set_title(res['meta']['studies'].get(st, {}).get('label', st), color=INK, fontsize=10)
    axs[0].set_ylabel(r'$L^2\langle m^2\rangle$ (' + agg + ')', color=INK)
    axs[-1].plot([], [], 'o', color=MUTED, mfc='white', ms=7, label=f'{family} (open)'); axs[-1].plot([], [], 'x', color=INK, ms=7, label='not stationary / unknown'); axs[-1].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(out); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('json'); ap.add_argument('--fig', choices=('ratio', 'conn', 'size', 'phase'), required=True)
    ap.add_argument('--P', type=int); ap.add_argument('--L', type=int, default=128); ap.add_argument('--q', default='I_R24')
    ap.add_argument('--study', nargs='*'); ap.add_argument('--agg', default='window'); ap.add_argument('--family', default='emu')
    ap.add_argument('--out', required=True); a = ap.parse_args(argv); res = json.loads(Path(a.json).read_text())
    if a.fig == 'phase':
        fig_phase(res, a.out, a.study[0], a.P, a.L, a.q, a.family)
    else:
        dict(ratio=fig_ratio_vs_R, conn=fig_conn, size=fig_IL_vs_L)[a.fig](res, a.out, a.study, family=a.family, agg=a.agg)


if __name__ == '__main__':
    main()
