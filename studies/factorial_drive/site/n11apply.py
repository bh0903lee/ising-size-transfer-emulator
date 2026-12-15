"""N11 site port, r3 (Audit full audit 2026-12-01, M03 and m02): result linking with verified provenance, and claim lineage.

A NEW module so that n11remote.py stays byte-identical: n11remote.py is an input of the canary code hash and is called by
the running remote windows (cardcheck, left, watch, reserve); changing it would invalidate the canary verdicts and swap code
under running windows. This module imports n11remote read-only and replaces only the result-linking step of apply() and
adds lineage to scan(). n11site.py (r3) calls it for both sides; the running sync keeps its in-memory r2 code until it is
restarted (site/DEVIATIONS.md section 3).

  python -B n11apply.py scan  --out OUT [--manifest F]    n11remote.scan + 'lineage' (claim history per job)
  python -B n11apply.py apply --out OUT --stage DIR < PLAN n11remote.apply with link_verified() for plan['link']

LINK POLICY (M03). For an incoming result B (stage pred + its done record) of job j:
  B invalid (sha256 != its record, job mismatch, unreadable, m/ec missing or not finite)  -> 'bad'; nothing changes.
  no pred here                                   -> link B's pred, then B's done (fdrive.publish order).
  pred here == B's bytes, done here              -> 'same' (nothing).
  pred here == B's bytes, no done                -> link B's done (it describes exactly these bytes).
  pred here = A != B, done here                  -> existing done kept untouched; 'conflict' (kept=A) if the done's sha256 is
                                                    A's, else 'unresolved' (inconsistent existing state, reported).
  pred here = A != B, no done                    -> A's OWN pending record is looked for (fdrive.publish writes
                                                    OUT/tmp/<j>.<host>.<pid>.json before linking it as done). Only if such
                                                    a record names job j with sha256(A), and A has finite m/ec and meta job
                                                    j, is THAT record linked as done ('recovered_own'). Otherwise the
                                                    conflict stays UNRESOLVED: no done is written, the job is not done.
A done is never built from B's record with A's sha256 (the r2 behaviour). Unresolved cases are recorded once per (job,
retained sha256, incoming sha256) in <stage>/../unresolved.jsonl-style report entries; n11site writes them to
OUT/site_sync/unresolved/ and raises ATTENTION while the job has no done record.
"""
import argparse, json, sys, uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import n11remote as Q  # noqa: E402  (read-only)


def npz_check(path, jid):
    """(finite, meta_job_ok, why) of a prediction file; numpy only (no fdrive / torch)."""
    try:
        import numpy as np
        d = np.load(path)
        if not all(k in d.files for k in ('m', 'ec')):
            return False, False, 'm or ec missing'
        fin = bool(np.isfinite(d['m']).all() and np.isfinite(d['ec']).all())
        mj = None
        if 'meta' in d.files:
            mj = json.loads(str(d['meta'])).get('job')
        return fin, mj == jid, ('' if fin else 'not finite') + ('' if mj == jid else f' meta job {mj!r} != {jid!r}')
    except Exception as e:
        return False, False, f'unreadable: {e!r}'[:300]


def own_pending(out, jid, sha):
    """fdrive.publish's own pending done record for these bytes (OUT/tmp/<jid>.<host>.<pid>.json with job and sha256)."""
    for f in sorted((Path(out) / 'tmp').glob(f'{jid}.*.json')) if (Path(out) / 'tmp').is_dir() else []:
        try:
            r = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if r.get('job') == jid and r.get('sha256') == sha:
            return f, r
    return None, None


def link_verified(out, stage, jid):
    """One job of plan['link'] under the M03 policy. Returns (kind, info)."""
    out, stage = Path(out), Path(stage); sp, sd = stage / 'pred' / f'{jid}.npz', stage / 'done' / f'{jid}.json'
    dp, dd = out / 'pred' / f'{jid}.npz', out / 'done' / f'{jid}.json'
    try:
        rec = json.loads(sd.read_text()); shb = Q.sha256(sp)
    except (OSError, ValueError) as e:
        return 'bad', dict(job=jid, why=f'stage unreadable: {e}')
    if rec.get('sha256') != shb or rec.get('job') != jid:
        return 'bad', dict(job=jid, why=f'incoming pred sha256 {shb} != its done record {rec.get("sha256")} (or job mismatch)')
    fb, mb, wb = npz_check(sp, jid)
    if not (fb and mb):
        return 'bad', dict(job=jid, why=f'incoming result invalid: {wb.strip()}')
    incoming = dict(sha256=shb, producer={k: rec.get(k) for k in ('host', 'gpu', 'device')})

    def cleanup():
        for f in (sp, sd):
            try:
                f.unlink()
            except OSError:
                pass
    if Q.link_excl(sp, dp):
        linked = Q.link_excl(sd, dd); cleanup()
        return ('linked' if linked else 'unresolved'), dict(job=jid, incoming=incoming, linked='pred+done' if linked else 'pred only (a done record appeared concurrently)')
    sha = Q.sha256(dp)
    if sha == shb:
        if dd.exists():
            cleanup(); return 'same', dict(job=jid, incoming=incoming)
        linked = Q.link_excl(sd, dd); cleanup()
        return ('linked_done_same_bytes' if linked else 'same'), dict(job=jid, incoming=incoming)
    fa, ma, wa = npz_check(dp, jid); retained = dict(sha256=sha, finite=fa, meta_job_ok=ma)
    if dd.exists():
        try:
            er = json.loads(dd.read_text())
        except (OSError, ValueError):
            er = {}
        retained['producer'] = {k: er.get(k) for k in ('host', 'gpu', 'device')}
        if er.get('sha256') == sha:
            return 'conflict', dict(job=jid, retained=retained, incoming=incoming, kept='retained (its own done record exists; untouched)',
                                    note='' if fa else 'retained result is not finite (existing done untouched; human check)')
        return 'unresolved', dict(job=jid, retained=retained, incoming=incoming, reason=f'existing done sha256 {er.get("sha256")} != retained pred')
    pf, pr = own_pending(out, jid, sha)
    if pf is not None and fa and ma:
        t = pf.with_name(f'.{pf.name}.recover.{uuid.uuid4().hex[:6]}'); t.write_text(json.dumps(pr, indent=1))
        ok = Q.link_excl(t, dd); t.unlink()
        retained['producer'] = {k: pr.get(k) for k in ('host', 'gpu', 'device')}
        return ('recovered_own' if ok else 'conflict'), dict(job=jid, retained=retained, incoming=incoming, own_pending=str(pf.name),
                                                             kept='retained; its OWN pending record linked as done')
    why = []
    if pf is None:
        why.append('no own pending record of the retained bytes (producer unknown)')
    if not fa or not ma:
        why.append(f'retained result invalid: {wa.strip()}')
    retained['producer'] = None if pf is None else {k: pr.get(k) for k in ('host', 'gpu', 'device')}
    return 'unresolved', dict(job=jid, retained=retained, incoming=incoming, reason='; '.join(why), kept='retained pred untouched; NO done record written')


def apply(out, stage, plan):
    """n11remote.apply for fails / mirrors / flags, with plan['link'] handled by link_verified (M03)."""
    rep = Q.apply(out, stage, {k: v for k, v in plan.items() if k != 'link'})
    rep.update(linked=[], same=[], conflict=[], bad=[], unresolved=[], recovered=[])
    for jid in plan.get('link', []):
        kind, info = link_verified(out, stage, jid)
        if kind in ('linked', 'linked_done_same_bytes'):
            rep['linked'].append(jid)
            if kind == 'linked_done_same_bytes':
                rep['same'].append(jid)
        elif kind == 'same':
            rep['same'].append(jid)
        elif kind == 'bad':
            rep['bad'].append([jid, info['why']])
        elif kind == 'recovered_own':
            rep['recovered'].append(info)
        else:
            rep[kind].append(info)
    return rep


def lineage(out):
    """job id -> real claim owners seen in OUT/jobs (current claim dir + renamed-aside .old_<id>_<8hex> dirs), excluding
    mirrors and reservations (they never compute). A takeover or a retry after a failure can resume from the job's
    checkpoint, so >1 owner means the result may combine segments from several cards."""
    jd = Path(out) / 'jobs'; res = {}
    for d in sorted(jd.iterdir()) if jd.is_dir() else []:
        if not d.is_dir():
            continue
        if d.name.startswith('.old_'):
            jid = d.name[len('.old_'):-9] if len(d.name) > 14 and d.name[-9] == '_' else None
        elif d.name.startswith('.'):
            continue
        else:
            jid = d.name
        if not jid:
            continue
        try:
            o = json.loads((d / 'owner.json').read_text())
        except (OSError, ValueError):
            res.setdefault(jid, []).append(dict(dir=d.name, unreadable=True)); continue
        if o.get(Q.MIRROR_TAG) or o.get(Q.RESERVE_TAG):
            continue
        res.setdefault(jid, []).append(dict(dir=d.name, host=o.get('host'), card=o.get('card'), token=(o.get('token') or '')[:8]))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['scan', 'apply']); ap.add_argument('--out', required=True); ap.add_argument('--stage'); ap.add_argument('--manifest')
    a = ap.parse_args(argv)
    if a.cmd == 'scan':
        st = Q.scan(a.out, a.manifest); st['lineage'] = lineage(a.out); print(json.dumps(st)); return 0
    print(json.dumps(apply(a.out, a.stage, json.loads(sys.stdin.read())))); return 0


if __name__ == '__main__':
    sys.exit(main())
