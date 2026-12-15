"""N11 site port: queue-side helper used on BOTH sides (stdlib only; never imports fdrive or torch).

On the remote copy it is run over ssh by n11site.py (NAS); on the NAS n11site.py imports it and calls the same functions on
the NAS OUT. Every write follows fdrive's own conventions (tmp file + exclusive os.link for results, tmp + os.replace for
json, claim directories that are only ever released with released.<token>, never deleted). Nothing here modifies or removes
an existing file of an OUT except (a) a mirror claim this program created (refresh / release / rename aside like fdrive's
own takeover) and (b) files in its own staging directory.

  python -B n11remote.py scan     --out OUT                      -> JSON state of OUT on stdout (done records, preds, fails, claims, flags)
  python -B n11remote.py apply    --out OUT --stage DIR < PLAN   apply a plan (JSON on stdin; see apply()) -> JSON report
  python -B n11remote.py verify   --root ROOT --list SHA256LIST  exit 0 iff every 'sha256  path' line matches under ROOT
  python -B n11remote.py cardcheck --out OUT --card HOST_gG      exit 3 iff >= 2 distinct jobs failed on this card (quarantine)
  python -B n11remote.py reserve  --out OUT --design F --groups G.. --host H [--loop S]   reservation claims (README section 4)
  python -B n11remote.py left     --out OUT --design F --skip G..   exit 7 iff every design job outside the skipped groups is done
  python -B n11remote.py nodecheck --out OUT --host H [--window 1800]   exit 3 iff >= 2 distinct cards of host H have a fail record
                                                      newer than --window s (server clock): node quarantine (audit B1/M4)
  python -B n11remote.py watch    --out OUT --host H --node N --pids DIR --qnode FILE [--design F --skip G..] [--loop 60]
                                                      per-node watcher: on node quarantine writes FILE and SIGTERMs this node's
                                                      fdrive workers (pid files in DIR, cmdline checked); on an A5000 node (--skip)
                                                      SIGTERMs workers that hold no live claim once only skipped groups are left
  python -B n11remote.py codehash --root ROOT          sha256 binding the canary to the code (manifest + COPY_LIST.sha256 + site code)
  python -B n11remote.py canaryok --file F --code-hash H [--max-age 86400]   exit 0 iff F is a passing canary verdict, fresh, same code

RESERVATIONS (README section 4). fdrive.claim treats an existing claim as free iff (owner host == this host and owner pid is
dead) or its newest file is older than stale_s (server clock) or released.<owner token> exists. A reservation is a claim
directory whose owner is host H (the big-memory node, nodeD) with pid RESERVE_PID (> Linux PID_MAX_LIMIT = 2**22, so never
alive): fdrive workers on H take it over at once (renamed aside, then a normal claim), workers on every other host see a
fresh foreign claim and skip the job. 'reserve' refreshes hb.reserve every S s (< stale_s) for every not-done job of the
groups, re-reserves a job whose claim was released (e.g. after a failure on H), and never touches a live real claim or a
live mirror. If the refresher stops, reservations go stale after stale_s and any worker may take the jobs.
"""
import argparse, hashlib, json, os, signal, socket, sys, time, uuid
from pathlib import Path

HOST = socket.gethostname()
MIRROR_TAG = 'n11site_mirror'
RESERVE_TAG = 'n11site_reserve'
RESERVE_PID = 2 ** 22 + 1


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def server_now(d):
    """Current time on the clock of the file server holding d (as fdrive.nas_now)."""
    d.mkdir(parents=True, exist_ok=True); f = d / f'.now.n11site.{HOST}.{os.getpid()}'; f.write_text(''); t = f.stat().st_mtime; f.unlink(); return t


def put_json(path, obj):
    t = path.with_name(f'.{path.name}.{HOST}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp'); t.write_text(json.dumps(obj, indent=1)); os.replace(t, path)


def link_excl(src, dst):
    """Exclusive hard link src -> dst (fdrive._link semantics, src kept). True if created, False if dst existed."""
    try:
        os.link(src, dst); return True
    except FileExistsError:
        return False


def parse_fail(name):
    """fdrive fail record name '<job>.<card>.<token6>.json' -> (job, card, token). card = '<host>_g<gpu>' (or a site-tagged card)."""
    parts = name[:-5].split('.')
    return parts[0], '.'.join(parts[1:-1]), parts[-1]


def scan(out, manifest=None):
    out = Path(out); now = server_now(out / 'jobs'); st = dict(host=HOST, out=str(out), now=now, done={}, pred=[], fail={}, fail_mtime={}, claims={}, flags={})
    st['manifest_sha256'] = sha256(manifest) if manifest and Path(manifest).is_file() else None
    for f in sorted((out / 'done').glob('*.json')) if (out / 'done').is_dir() else []:
        try:
            st['done'][f.stem] = f.read_text()
        except OSError:
            pass
    st['pred'] = sorted(p.stem for p in (out / 'pred').glob('*.npz')) if (out / 'pred').is_dir() else []
    for f in sorted((out / 'fail').glob('*.json')) if (out / 'fail').is_dir() else []:
        try:
            st['fail'][f.name] = json.loads(f.read_text()); st['fail_mtime'][f.name] = f.stat().st_mtime
        except (OSError, ValueError):
            st['fail'][f.name] = None
    for d in sorted((out / 'jobs').iterdir()) if (out / 'jobs').is_dir() else []:
        if d.name.startswith('.') or not d.is_dir():
            continue
        try:
            o = json.loads((d / 'owner.json').read_text())
        except (OSError, ValueError):
            o = None
        try:
            age = now - max(x.stat().st_mtime for x in [d, *d.iterdir()])
        except (OSError, ValueError):
            age = None
        rel = bool(o) and (d / f"released.{o.get('token')}").exists()
        st['claims'][d.name] = dict(owner=o, age=age, released=rel)
    for k in ('STOP', 'FAILED', 'DONE'):
        if (out / k).exists():
            st['flags'][k] = (out / k).read_text()[:2000]
    return st


def apply(out, stage, plan):
    """plan = {
         'link':    [job ids]   stage/pred/<id>.npz + stage/done/<id>.json -> OUT/pred, OUT/done (pred first, sha256 must equal
                                the done record; exclusive links; an existing pred with other bytes is a conflict and its done
                                record is NOT linked; an existing pred with the same bytes only gets the missing done record)
         'fails':   {name: record}   new fail records (exclusive create; existing names untouched)
         'mirrors': {id: owner}      claims of the OTHER site to mirror here (owner: its owner.json, host already site-tagged)
         'flags':   {'FAILED'|'DONE': text}   create the flag file if absent
       } -> report. Mirrors: a job's mirror is created only if OUT/jobs/<id> does not exist (or is an old released mirror of
    ours, renamed aside first like fdrive's takeover); refreshed (hb.mirror rewritten -> fresh server mtime) while wanted;
    released (released.<token>, fdrive's own release marker) when no longer wanted. A real claim is never touched."""
    out, stage = Path(out), Path(stage); rep = dict(linked=[], same=[], conflict=[], bad=[], fails=[], mirror_new=[], mirror_refresh=[], mirror_release=[], mirror_blocked=[], flags=[])
    for x in ('pred', 'done', 'fail', 'jobs'):
        (out / x).mkdir(parents=True, exist_ok=True)
    for jid in plan.get('link', []):
        sp, sd = stage / 'pred' / f'{jid}.npz', stage / 'done' / f'{jid}.json'
        try:
            rec = json.loads(sd.read_text()); sha = sha256(sp)
        except (OSError, ValueError) as e:
            rep['bad'].append([jid, f'stage unreadable: {e}']); continue
        if rec.get('sha256') != sha or rec.get('job') != jid:
            rep['bad'].append([jid, f'stage pred sha256 {sha} != done record {rec.get("sha256")} (or job mismatch)']); continue
        dp, dd = out / 'pred' / f'{jid}.npz', out / 'done' / f'{jid}.json'
        if not link_excl(sp, dp):
            sh = sha256(dp)
            if sh != sha:
                c = dict(job=jid, sha_here=sh, sha_other=sha, other_record=rec, kept='existing pred here (first result kept, fdrive rule)', done_linked=False)
                if not dd.exists():   # as fdrive.publish: done record = the arriving run's record with the sha256 of the KEPT file
                    t = stage / 'done' / f'.{jid}.conflict.{uuid.uuid4().hex[:6]}.json'
                    t.write_text(json.dumps(dict(rec, sha256=sh, site_conflict=dict(note='pred existed without a done record and differs from the '
                                                 'arriving result; this record binds the EXISTING pred (first result kept)', arriving_sha256=sha)), indent=1))
                    c['done_linked'] = link_excl(t, dd); t.unlink()
                rep['conflict'].append(c); continue
            rep['same'].append(jid)
        if link_excl(sd, dd):
            rep['linked'].append(jid)
        for f in (sp, sd):
            try:
                f.unlink()
            except OSError:
                pass
    for name, r in plan.get('fails', {}).items():
        p = out / 'fail' / name
        if not p.exists():
            t = p.with_name(f'.{name}.{uuid.uuid4().hex[:6]}.tmp'); t.write_text(json.dumps(r, indent=1))
            if link_excl(t, p):
                rep['fails'].append(name)
            t.unlink()
    want = plan.get('mirrors')
    if want is not None:
        jd = out / 'jobs'
        for jid, o in want.items():
            d = jd / jid
            try:
                cur = json.loads((d / 'owner.json').read_text()) if d.exists() else None
            except (OSError, ValueError):
                cur = 'unreadable'
            if isinstance(cur, dict) and cur.get(RESERVE_TAG) and not cur.get(MIRROR_TAG):
                try:
                    os.rename(d, jd / f'.old_{jid}_{uuid.uuid4().hex[:8]}'); cur = None
                except OSError:
                    rep['mirror_blocked'].append(jid); continue
            if isinstance(cur, dict) and cur.get(MIRROR_TAG):
                if cur.get('token') == o['token'] and not (d / f"released.{cur['token']}").exists():
                    put_json(d / 'hb.mirror', dict(t=time.time(), by=HOST)); rep['mirror_refresh'].append(jid); continue
                if not (d / f"released.{cur['token']}").exists():
                    (d / f"released.{cur['token']}").write_text(str(time.time()))
                try:
                    os.rename(d, jd / f'.old_{jid}_{uuid.uuid4().hex[:8]}')
                except OSError:
                    rep['mirror_blocked'].append(jid); continue
                cur = None
            if cur is None and not d.exists():
                try:
                    os.mkdir(d)
                except FileExistsError:
                    rep['mirror_blocked'].append(jid); continue
                put_json(d / 'owner.json', {**o, MIRROR_TAG: True, 't': time.time()}); put_json(d / 'hb.mirror', dict(t=time.time(), by=HOST))
                rep['mirror_new'].append(jid)
            else:
                rep['mirror_blocked'].append(jid)        # a real claim here: both sites run it (identical RNG stream); first result kept
        for d in sorted(jd.iterdir()):
            if d.name.startswith('.') or not d.is_dir() or d.name in want:
                continue
            try:
                cur = json.loads((d / 'owner.json').read_text())
            except (OSError, ValueError):
                continue
            if cur.get(MIRROR_TAG) and not (d / f"released.{cur['token']}").exists():
                (d / f"released.{cur['token']}").write_text(str(time.time())); rep['mirror_release'].append(d.name)
    for k, txt in plan.get('flags', {}).items():
        if k in ('FAILED', 'DONE') and not (out / k).exists():
            (out / k).write_text(txt); rep['flags'].append(k)
    return rep


def cardcheck(out, card):
    """GPU fault policy 2: number of distinct jobs with a fail record of this card (fdrive name '<job>.<card>.<tok>.json')."""
    jobs = set()
    for f in (Path(out) / 'fail').glob('*.json') if (Path(out) / 'fail').is_dir() else []:
        j, c, _ = parse_fail(f.name)
        if c == card:
            jobs.add(j)
    return sorted(jobs)


def _alive(pid):
    try:
        os.kill(int(pid), 0); return True
    except ProcessLookupError:
        return False
    except (PermissionError, ValueError, TypeError, OverflowError):
        return True


def reserve_once(out, ids, host, dead_after_s=300, mirror_dead_s=600):
    """Reservation refresher (README section 4). A real claim of the reserved host whose worker is gone is reserved again at
    once: on that host by pid liveness, elsewhere when its newest file is older than dead_after_s (heartbeat every 60 s)."""
    out = Path(out); jd = out / 'jobs'; jd.mkdir(parents=True, exist_ok=True); rep = dict(new=[], refresh=[], kept=[], dead=[]); now = server_now(jd)
    for jid in ids:
        if (out / 'done' / f'{jid}.json').exists():
            continue
        d = jd / jid
        if d.exists():
            try:
                cur = json.loads((d / 'owner.json').read_text())
            except (OSError, ValueError):
                rep['kept'].append(jid); continue          # being created by a worker right now
            if not (d / f"released.{cur.get('token')}").exists():
                if cur.get(RESERVE_TAG) and not cur.get(MIRROR_TAG):
                    put_json(d / 'hb.reserve', dict(t=time.time(), by=HOST)); rep['refresh'].append(jid); continue
                dead = False
                if cur.get(MIRROR_TAG):      # re-audit M1: a mirror not refreshed by sync for mirror_dead_s (sync refreshes every 300 s)
                    try:
                        dead = now - max(x.stat().st_mtime for x in [d, *d.iterdir()]) > mirror_dead_s
                    except (OSError, ValueError):
                        dead = False
                elif cur.get('host') == host:
                    if HOST == host:
                        dead = not _alive(cur.get('pid'))
                    else:
                        try:
                            dead = now - max(x.stat().st_mtime for x in [d, *d.iterdir()]) > dead_after_s
                        except (OSError, ValueError):
                            dead = False
                if not dead:
                    rep['kept'].append(jid); continue          # live real claim or mirror
                rep['dead'].append(jid)
            try:                                              # released (finished elsewhere or failed): reserve again
                os.rename(d, jd / f'.old_{jid}_{uuid.uuid4().hex[:8]}')
            except OSError:
                continue
        try:
            os.mkdir(d)
        except FileExistsError:
            continue
        put_json(d / 'owner.json', {'host': host, 'pid': RESERVE_PID, 'card': f'{host}_reserved', 'token': uuid.uuid4().hex, 't': time.time(), RESERVE_TAG: True})
        put_json(d / 'hb.reserve', dict(t=time.time(), by=HOST)); rep['new'].append(jid)
    return rep


def nodecheck(out, host, window_s):
    """Cards ('<host>_g<k>') of this host with a fail record whose server mtime is within window_s."""
    fd = Path(out) / 'fail'; now = server_now(Path(out) / 'jobs'); cards = {}
    for f in fd.glob('*.json') if fd.is_dir() else []:
        j, c, _ = parse_fail(f.name)
        if c.startswith(f'{host}_g'):
            try:
                if now - f.stat().st_mtime <= window_s:
                    cards.setdefault(c, []).append(j)
            except OSError:
                pass
    return cards


def holds_claim(out, pid):
    for d in (Path(out) / 'jobs').iterdir():
        if d.name.startswith('.'):
            continue
        try:
            o = json.loads((d / 'owner.json').read_text())
        except (OSError, ValueError):
            continue
        if o.get('host') == HOST and o.get('pid') == pid and not (d / f"released.{o.get('token')}").exists():
            return d.name
    return None


def worker_pids(pids_dir, node):
    """pid files '<node>_g<k>.pid' written by the window loop; only pids whose cmdline is an fdrive worker."""
    out = {}
    for f in Path(pids_dir).glob(f'{node}_g*.pid'):
        try:
            pid = int(f.read_text().strip()); cl = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        except (OSError, ValueError):
            continue
        if b'fdrive.py' in cl and b'worker' in cl:
            out[f.name] = pid
    return out


def watch_once(a, design):
    rep = dict(t=time.strftime('%F %T'), host=HOST)
    cards = nodecheck(a.out, a.host, a.window)
    if len(cards) >= 2 and not Path(a.qnode).exists():
        put_json(Path(a.qnode), dict(node=a.node, host=a.host, cards=cards, window_s=a.window, t=time.time(), why='>= 2 cards of this node failed within the window (audit B1/M4); release: check, delete this file, re-run canary + launch'))
    if Path(a.qnode).exists():
        for name, pid in worker_pids(a.pids, a.node).items():
            os.kill(pid, signal.SIGTERM); rep.setdefault('killed_node_quarantine', []).append([name, pid])
        rep['node_quarantined'] = True; return rep
    if a.skip and design:
        # re-audit M1: a worker of this node holding a claim on a skipped-group job (e.g. a stale reservation was taken over)
        # is stopped at once; when its pid is dead, its claim is renamed aside (fdrive takeover style, never deleted), so the
        # big node's refresher re-reserves the job within one interval. Checks only the skipped-group job directories.
        mine = worker_pids(a.pids, a.node); by_pid = {pid: name for name, pid in mine.items()}; jd = Path(a.out) / 'jobs'
        for jid in [j for j, g in design.items() if g in a.skip]:
            d = jd / jid
            try:
                o = json.loads((d / 'owner.json').read_text())
            except (OSError, ValueError):
                continue
            if o.get('host') != HOST or o.get('pid') not in by_pid or (d / f"released.{o.get('token')}").exists():
                continue
            pid = o['pid']; os.kill(pid, signal.SIGTERM); t0 = time.time()
            while _alive(pid) and Path(f'/proc/{pid}').exists() and time.time() - t0 < 60:
                time.sleep(0.5)
            if Path(f'/proc/{pid}').exists():
                rep.setdefault('alert_skip_claim_not_stopped', []).append([jid, pid]); continue
            dst = jd / f'.old_{jid}_{uuid.uuid4().hex[:8]}'
            try:
                os.rename(d, dst); rep.setdefault('stopped_skip_claim', []).append([jid, by_pid[pid], pid, dst.name])
            except OSError as e:
                rep.setdefault('alert_skip_claim_not_moved', []).append([jid, pid, repr(e)])
        left = [j for j, g in design.items() if g not in a.skip and not (Path(a.out) / 'done' / f'{j}.json').exists()]
        rep['left_outside_skip'] = len(left)
        if not left:
            for name, pid in worker_pids(a.pids, a.node).items():
                c = holds_claim(a.out, pid)
                if c:
                    rep.setdefault('alert_busy_with', []).append([name, pid, c])   # should not happen (reservation)
                else:
                    os.kill(pid, signal.SIGTERM); rep.setdefault('killed_idle', []).append([name, pid])
    return rep


def code_hash(root):
    """Binds a canary verdict to the code: FREEZE_MANIFEST.json, COPY_LIST.sha256 (inputs incl. checkpoints) and the site code."""
    fd = Path(root) / 'studies' / 'factorial_drive'; h = hashlib.sha256()
    for f in [fd / 'FREEZE_MANIFEST.json', fd / 'site' / 'COPY_LIST.sha256', fd / 'site' / 'n11remote.py', fd / 'site' / 'canary.py']:
        h.update(f'{f.name} {sha256(f)}\n'.encode())
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['scan', 'apply', 'verify', 'cardcheck', 'reserve', 'left', 'nodecheck', 'watch', 'codehash', 'canaryok'])
    ap.add_argument('--manifest'); ap.add_argument('--window', type=float, default=1800); ap.add_argument('--node'); ap.add_argument('--pids'); ap.add_argument('--qnode')
    ap.add_argument('--file'); ap.add_argument('--code-hash'); ap.add_argument('--max-age', type=float, default=86400)
    ap.add_argument('--design'); ap.add_argument('--groups', nargs='*', default=[]); ap.add_argument('--skip', nargs='*', default=[]); ap.add_argument('--host')
    ap.add_argument('--loop', type=int, default=0); ap.add_argument('--out'); ap.add_argument('--stage')
    ap.add_argument('--root'); ap.add_argument('--list'); ap.add_argument('--card')
    a = ap.parse_args(argv)
    if a.cmd == 'scan':
        print(json.dumps(scan(a.out, a.manifest))); return 0
    if a.cmd == 'apply':
        print(json.dumps(apply(a.out, a.stage, json.loads(sys.stdin.read())))); return 0
    if a.cmd == 'verify':
        bad = []; n = 0
        for line in Path(a.list).read_text().splitlines():
            if not line.strip():
                continue
            h, rel = line.split(None, 1); n += 1; p = Path(a.root) / rel
            if not p.is_file() or sha256(p) != h:
                bad.append(rel)
        print(json.dumps(dict(n=n, bad=bad[:20], n_bad=len(bad)))); return 1 if bad else 0
    if a.cmd == 'codehash':
        print(code_hash(a.root)); return 0
    if a.cmd == 'canaryok':
        try:
            v = json.loads(Path(a.file).read_text()); age = server_now(Path(a.file).parent) - Path(a.file).stat().st_mtime
        except (OSError, ValueError) as e:
            print(json.dumps(dict(ok=False, why=f'no verdict: {e}'))); return 1
        why = [w for w, bad in (('not passed', not v.get('pass')), (f'stale ({age:.0f} s)', age > a.max_age), ('other code hash', v.get('code_hash') != a.code_hash)) if bad]
        print(json.dumps(dict(ok=not why, why=why, file=a.file))); return 0 if not why else 1
    if a.cmd == 'nodecheck':
        c = nodecheck(a.out, a.host, a.window); print(json.dumps(dict(host=a.host, recent_failed_cards=c))); return 3 if len(c) >= 2 else 0
    if a.cmd == 'cardcheck':
        j = cardcheck(a.out, a.card); print(json.dumps(dict(card=a.card, failed_jobs=j))); return 3 if len(j) >= 2 else 0
    design = json.loads(Path(a.design).read_text())['jobs'] if a.design else {}
    if a.cmd == 'left':
        n = [j for j, g in design.items() if g not in a.skip and not (Path(a.out) / 'done' / f'{j}.json').exists()]
        print(json.dumps(dict(left_outside_skip=len(n)))); return 7 if not n else 0
    if a.cmd == 'watch':
        while True:
            try:
                r = watch_once(a, design)
            except OSError as e:
                r = dict(t=time.strftime('%F %T'), error=repr(e))
            if len(r) > 3 or r.get('node_quarantined'):
                print(json.dumps(r), flush=True)
            if not a.loop:
                return 3 if r.get('node_quarantined') else 0
            time.sleep(a.loop)
    if a.cmd == 'reserve':
        ids = [j for j, g in design.items() if g in a.groups]
        while True:
            r = reserve_once(a.out, ids, a.host); print(time.strftime('%F %T'), json.dumps({k: (len(v) if k != 'dead' else v) for k, v in r.items()}), flush=True)
            if not a.loop:
                return 0
            time.sleep(a.loop)


if __name__ == '__main__':
    sys.exit(main())
