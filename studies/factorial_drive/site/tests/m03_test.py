"""M03 combination test of n11apply.apply (scratch dirs only). Usage: python -B tests/m03_test.py SCRATCH_DIR SITE_DIR"""
import sys, json, shutil, itertools
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv[2]); import n11apply as AP, n11remote as Q
S = Path(sys.argv[1])
KINDS = ('linked', 'same', 'conflict', 'bad', 'unresolved', 'recovered')

def npz(path, jid, val):
    np.savez(path, m=np.array([[val, 1.0]]), ec=np.array([[0.5, 0.5]]), meta=np.array(json.dumps(dict(job=jid)))); return Q.sha256(path)

def stage(st, jid, B, bval):
    shb = npz(st / 'pred' / f'{jid}.npz', jid, bval)
    (st / 'done' / f'{jid}.json').write_text(json.dumps(dict(job=jid, host='producerB', gpu='1', device='B-dev', sha256=shb if B != 'shamismatch' else '0' * 64)))
    return shb

rows = []; ok_all = True
for A, B, D, SB, PEND in itertools.product(['absent', 'finite', 'nonfinite'], ['valid', 'nonfinite', 'shamismatch'], ['done', 'nodone'], ['same', 'diff'], ['pending', 'nopending']):
    if A == 'absent' and (D == 'done' or SB == 'same' or PEND == 'pending'):
        continue
    if SB == 'same' and (B == 'shamismatch' or (A == 'finite') != (B == 'valid')):
        continue                      # identical bytes: B valid iff A finite
    if D == 'done' and PEND == 'pending':
        continue
    jid = 'J'; case = f'A={A} B={B} {D} {SB} {PEND}'; base = S / case.replace(' ', '_').replace('=', ''); out, st = base / 'OUT', base / 'stage'
    for d in (out / 'pred', out / 'done', out / 'tmp', st / 'pred', st / 'done'):
        d.mkdir(parents=True)
    bval = 2.0 if B != 'nonfinite' else np.nan
    if SB == 'same':
        bval = 2.0 if A == 'finite' else np.nan
    shb = stage(st, jid, B, bval); sha_a = None
    if A != 'absent':
        if SB == 'same':
            shutil.copy(st / 'pred' / f'{jid}.npz', out / 'pred' / f'{jid}.npz'); sha_a = shb
        else:
            sha_a = npz(out / 'pred' / f'{jid}.npz', jid, 3.0 if A == 'finite' else np.nan)
        if D == 'done':
            (out / 'done' / f'{jid}.json').write_text(json.dumps(dict(job=jid, host='producerA', gpu='0', device='A-dev', sha256=sha_a)))
        if PEND == 'pending':
            (out / 'tmp' / f'{jid}.hostA.123.json').write_text(json.dumps(dict(job=jid, host='producerA', gpu='0', device='A-dev', sha256=sha_a)))
    done_before = (out / 'done' / f'{jid}.json').read_bytes() if (out / 'done' / f'{jid}.json').exists() else None
    r1 = AP.apply(out, st, dict(link=[jid]))
    pa = Q.sha256(out / 'pred' / f'{jid}.npz') if (out / 'pred' / f'{jid}.npz').exists() else None
    dn = json.loads((out / 'done' / f'{jid}.json').read_text()) if (out / 'done' / f'{jid}.json').exists() else None
    inv = []
    if dn is not None:
        if dn['sha256'] != pa: inv.append('done sha256 != retained bytes')
        if pa != shb and dn['host'] == 'producerB': inv.append('incoming producer attached to other bytes')
        if done_before is None and not np.isfinite(np.load(out / 'pred' / f'{jid}.npz')['m']).all(): inv.append('new done for nonfinite bytes')
        if done_before is None and B != 'valid' and dn['host'] == 'producerB': inv.append('invalid incoming produced a done')
    if done_before is not None and (out / 'done' / f'{jid}.json').read_bytes() != done_before: inv.append('existing done changed')
    if A != 'absent' and pa != sha_a: inv.append('retained pred changed')
    snap = sorted((p.relative_to(out).as_posix(), Q.sha256(p)) for p in out.rglob('*') if p.is_file())
    stage(st, jid, B, bval)            # the same incoming again (next sync round)
    r2 = AP.apply(out, st, dict(link=[jid]))
    if sorted((p.relative_to(out).as_posix(), Q.sha256(p)) for p in out.rglob('*') if p.is_file()) != snap: inv.append('re-apply changed OUT (not idempotent)')
    k1, k2 = next(k for k in KINDS if r1[k]), next(k for k in KINDS if r2[k])
    ok_all &= not inv; rows.append(dict(case=case, first=k1, second=k2, done_producer=(dn or {}).get('host'), ok=not inv, problems=inv))
    print(f"{case:44s} {k1:10s} -> {k2:10s} done by {str((dn or {}).get('host')):9s} {'OK' if not inv else inv}")
print(('ALL INVARIANTS OK' if ok_all else 'FAILURES'), len(rows), 'cases')
json.dump(rows, open(S / 'm03_tests.json', 'w'), indent=1)
