"""N11 site port: run fdrive WORKERS on the remote site 'nodeE' (site/nodes.json), lock + score stay on the NAS (README.md).
Run on the NAS host nodeA with the eoh python. fdrive.py and every frozen file are used unchanged (read-only import).

  python -B n11site.py copylist                 write site/COPY_LIST.txt + COPY_LIST.sha256 (repo-relative files the remote workers need)
  python -B n11site.py push [--dry-run]         rsync that list + the site helpers to <root> on the shared remote NFS, verify every
                                                sha256 there, then run 'fdrive.py freezecheck' there (exit 1 unless 'freeze ok')
  python -B n11site.py cards                    nvidia-smi UUID table of every node -> site/cards_<site>.json (+ pushed)
  python -B n11site.py launch [--nodes c1 ..] [--dry-run]   tmux session per node, one worker window per card (idempotent)
  python -B n11site.py sync [--loop 300]        remote OUT <-> NAS OUT: completed results, fail records, claim mirrors (idempotent)
  python -B n11site.py stop                     touch the REMOTE OUT/STOP (workers finish their current job); rm it to resume
  python -B n11site.py status                   remote + NAS fdrive status, quarantines, last sync report
  python -B n11site.py eta --a5000 F --a6000 F [--nas-gpus N]   makespan from bench.json x measured speed ratios (no GPU)
  python -B n11site.py canary [--nodes ..]      one short real rollout per idle card into a scratch OUT + versions -> verdicts
                                                site/cards/CANARY_<site>_<node>_g<g>.json (launch refuses a card without a fresh
                                                passing verdict for the current code hash)
  python -B n11site.py clear-failed --confirm   human-run: rename NAS OUT/FAILED and remote OUT/FAILED to FAILED.cleared_<utc>
  python -B n11site.py pairs --jobs ID.. --node N --gpu G [--dry-run]   rerun done jobs on the other card model into a scratch OUT
  python -B n11site.py pairs --compare --node N [--jobs ID..]           fetch them and compare with the NAS results
Options for tests (smoke): --remote-out REL (relative to the remote root; default the production OUT),
  --nas-out PATH (default the production OUT), --cfg PATH (design whose job ids may be synced; default cfg.json), --tag NAME
  (staging directory name; default prod).
"""
import argparse, hashlib, json, os, shlex, subprocess, sys, time
from pathlib import Path

SITE_DIR = Path(__file__).resolve().parent
FD = SITE_DIR.parent
REPO = FD.parents[1]
sys.path.insert(0, str(SITE_DIR))
import n11remote as Q  # noqa: E402
import n11apply as AP  # noqa: E402  (r3, M03/m02: verified linking + claim lineage; n11remote.py unchanged)

TAB = json.loads((SITE_DIR / 'nodes.json').read_text())
SITE = TAB['site']; ROOT = TAB['root']; PY = TAB['py']
RFD = f'{ROOT}/studies/factorial_drive'
PROD_REL = 'studies/factorial_drive/OUT'
CTL = ['-o', 'ConnectTimeout=100', '-o', 'BatchMode=yes', '-o', 'ServerAliveInterval=30', '-o', 'ControlMaster=auto',
       '-o', 'ControlPath=~/.ssh/cm_n11site_%C', '-o', 'ControlPersist=1800']
SITE_FILES = ['n11remote.py', 'n11apply.py', 'canary.py', 'memprobe.py', 'nodes.json', 'README.md', 'COPY_LIST.txt', 'COPY_LIST.sha256', 'design_jobs.json']
WATCH_S, RESERVE_S, NODE_WINDOW_S, CANARY_MAX_AGE_S = 10, 20, 1800, 86400


def node(name):
    return next(n for n in TAB['nodes'] if n['name'] == name)


def ssh_cmd(n):
    return [n['ssh'][0], *CTL, *n['ssh'][1:]]


def run_ssh(n, cmd, inp=None, timeout=900):
    return subprocess.run(ssh_cmd(n) + [cmd], input=inp, capture_output=True, text=True, timeout=timeout)


def rsync(n, args, timeout=3600):
    e = ' '.join(shlex.quote(x) for x in [n['ssh'][0], *CTL, *n['ssh'][1:-1]])
    r = subprocess.run(['rsync', '-e', e, *[a.replace('REMOTE:', n['ssh'][-1] + ':') for a in args]], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f'rsync {args[-2:]} rc {r.returncode}: {r.stderr[-800:]}')
    return r


def log(*a):
    print(time.strftime('%F %T'), *a, flush=True)


def fdrive():
    sys.path.insert(0, str(FD)); import fdrive as F  # noqa: E402  (read-only use: design, paths)
    return F


# ------------------------------------------------------------------------------------------------ copy

def copy_list():
    """Every file a remote worker reads (traced: freezecheck + jobs + load_model + rollout, see README section 2):
    the manifest's files (code, cfg, pinned external cfgs) + the manifest itself + OUT_bench/bench.json (job order) + per
    model its checkpoint and, for factorial models, its out_full/done/fine_*.json record (sha256 + inventory digest).
    NOT copied: references (truth), I9/N9 prediction and score files (scoring only, NAS)."""
    F = fdrive(); cfg = F.load_cfg(); rel = lambda p: os.path.relpath(os.path.realpath(p), REPO)
    files = set(json.loads(F.MANIFEST.read_text())['files']) | {rel(F.MANIFEST), rel(FD / 'OUT_bench' / 'bench.json')}
    for m in F.models(cfg):
        files.add(rel(F.net_path(cfg, m)))
        if m['kind'] == 'factorial':
            files.add(rel(F.res(cfg['factorial']['store']) / 'done' / f"{Path(m['net']).parent.name}.json"))
    return sorted(files)


def cmd_copylist(a):
    F = fdrive(); J = F.jobs(F.load_cfg(), F._bench(F.PROD_OUT))
    (SITE_DIR / 'design_jobs.json').write_text(json.dumps(dict(note='fdrive.jobs(cfg.json) in run order: job id -> group (for n11remote reserve / left)',
                                                               jobs={j['id']: j['group'] for j in J}), indent=0))
    L = copy_list(); (SITE_DIR / 'COPY_LIST.txt').write_text('\n'.join(L) + '\n')
    (SITE_DIR / 'COPY_LIST.sha256').write_text(''.join(f'{Q.sha256(REPO / f)}  {f}\n' for f in L))
    size = sum((REPO / f).stat().st_size for f in L); log(f'{len(L)} files, {size / 1e6:.1f} MB -> site/COPY_LIST.txt, COPY_LIST.sha256'); return 0


def cmd_push(a):
    cmd_copylist(a); v = node(TAB['via'])
    if a.dry_run:
        log('dry run: rsync -a --files-from=site/COPY_LIST.txt', REPO, f"{v['ssh'][-1]}:{ROOT}/"); return 0
    run_ssh(v, f'mkdir -p {RFD}/site/cards')
    rsync(v, ['-a', f'--files-from={SITE_DIR / "COPY_LIST.txt"}', f'{REPO}/', f'REMOTE:{ROOT}/'])
    rsync(v, ['-a', *[str(SITE_DIR / f) for f in SITE_FILES + [f'cards_{SITE}.json'] if (SITE_DIR / f).exists()], f'REMOTE:{RFD}/site/'])
    r = run_ssh(v, f'cd {RFD}/site && {PY} -B n11remote.py verify --root {ROOT} --list COPY_LIST.sha256'); log('sha256 verify:', r.stdout.strip(), r.stderr.strip()[-300:])
    if r.returncode:
        return 1
    r = run_ssh(v, f'cd {RFD} && CUDA_VISIBLE_DEVICES= {PY} -B fdrive.py freezecheck --cfg {RFD}/cfg.json'); log(f'remote freezecheck ({v["name"]}):', r.stdout.strip()[-1500:], r.stderr.strip()[-500:])
    return 0 if r.returncode == 0 and 'freeze ok' in r.stdout else 1


def cmd_cards(a):
    tab = {}
    for n in TAB['nodes']:
        r = run_ssh(n, 'hostname; nvidia-smi --query-gpu=index,uuid,name,memory.total --format=csv,noheader', timeout=300)
        lines = r.stdout.strip().splitlines()
        if r.returncode or not lines:
            log(n['name'], 'unreachable', r.stderr[-200:]); continue
        g = {}
        for ln in lines[1:]:
            i, u, nm, mem = [x.strip() for x in ln.split(',')]
            g[i] = dict(uuid=u, name=nm, memory=mem)
        tab[n['name']] = dict(host=lines[0].strip(), ip=n['ip'], gpus=g, used={str(x): g.get(str(x)) for x in n['gpus']})
        if lines[0].strip() != n['host']:
            log(f"WARNING {n['name']}: hostname {lines[0].strip()} != table host {n['host']}")
    rec = dict(site=SITE, t_utc=time.strftime('%F %T', time.gmtime()), nodes=tab,
               note='card = (site, node, gpu index in PCI bus order = nvidia-smi index, uuid); fdrive records only <hostname>_g<gpu>')
    (SITE_DIR / f'cards_{SITE}.json').write_text(json.dumps(rec, indent=1))
    try:
        rsync(node(TAB['via']), ['-a', str(SITE_DIR / f'cards_{SITE}.json'), f'REMOTE:{RFD}/site/'])
    except RuntimeError as e:
        log('push of the cards table failed:', e)
    log(json.dumps({k: {g: (v['used'][g] or {}).get('uuid') for g in v['used']} for k, v in tab.items()})); return 0


# ------------------------------------------------------------------------------------------------ launch

def node_script(n, skip_groups, reserve_groups=()):
    out = f'{RFD}/OUT'; lc = f'{ROOT}/libcuda_link'; ses = TAB['tmux']; lines = ['set -e', f'cd {RFD}',
          f'[ "$(hostname)" = {n["host"]} ] || {{ echo "node {n["name"]}: hostname $(hostname) != {n["host"]}"; exit 4; }}',
          f'[ -e {TAB["libcuda_target"]} ] || {{ echo "{TAB["libcuda_target"]} missing"; exit 3; }}', f'mkdir -p {lc} {out}/logs {RFD}/site/cards',
          f'[ -e {lc}/libcuda.so ] || ln -sfn {TAB["libcuda_target"]} {lc}/libcuda.so',
          f'CUDA_VISIBLE_DEVICES= {PY} -B fdrive.py freezecheck --cfg {RFD}/cfg.json | tail -1 | grep -q "^freeze ok" || {{ echo "node {n["name"]}: freeze does not verify"; exit 5; }}',
          f'CH=$({PY} -B site/n11remote.py codehash --root {ROOT})', f'mkdir -p {RFD}/site/cards/pids',
          f'win() {{ if ! tmux has-session -t {ses} 2>/dev/null; then tmux new-session -d -s {ses} -n "$1" "$2"; echo "started $1"; '
          f'elif ! tmux list-windows -t {ses} -F "#{{window_name}}" | grep -qx "$1"; then tmux new-window -d -t {ses} -n "$1" "$2"; echo "started $1"; '
          f'else echo "running $1"; fi; }}']
    qn = f'{RFD}/site/cards/QUARANTINE_NODE_{SITE}_{n["name"]}.json'; pids = f'{RFD}/site/cards/pids'
    for g in n['gpus']:
        card = f"{n['host']}_g{g}"; L = f'{out}/logs/worker_{SITE}_{n["name"]}_{card}.log'; qf = f'{RFD}/site/cards/QUARANTINE_{SITE}_{n["name"]}_g{g}.json'
        vf = f'{RFD}/site/cards/CANARY_{SITE}_{n["name"]}_g{g}.json'; pf = f'{pids}/{n["name"]}_g{g}.pid'
        guard = ''
        if skip_groups:   # reservation (README section 4): an A5000 window stops for good once only skipped groups are left
            guard = (f'{PY} -B {RFD}/site/n11remote.py left --out {out} --design {RFD}/site/design_jobs.json --skip {" ".join(skip_groups)} >> $L 2>&1; '
                     f'[ $? -eq 7 ] && {{ echo "$(date "+%F %T") only {"/".join(skip_groups)} left: A5000 window ends" >> $L; break; }}; ')
        loop = (f'cd {RFD}; export CUDA_DEVICE_ORDER=PCI_BUS_ID TRITON_LIBCUDA_PATH={lc}; L={L}; n=0; '
                f'while [ $n -lt 40 ]; do [ -e {out}/STOP ] || [ -e {out}/FAILED ] || [ -e {out}/DONE ] && break; '
                f'[ -e {qf} ] && {{ echo "$(date "+%F %T") card quarantined ({qf})" >> $L; break; }}; '
                f'[ -e {qn} ] && {{ echo "$(date "+%F %T") node quarantined ({qn})" >> $L; break; }}; '
                f'{PY} -B site/n11remote.py cardcheck --out {out} --card {card} > {qf}.tmp 2>&1; '
                f'if [ $? -eq 3 ]; then mv {qf}.tmp {qf}; echo "$(date "+%F %T") QUARANTINE: 2 distinct jobs failed on {card}" >> $L; break; fi; rm -f {qf}.tmp; '
                f'if nvidia-smi -i {g} --query-compute-apps=pid --format=csv,noheader | grep -q .; then echo "$(date "+%F %T") GPU {g} busy: retry in 600 s" >> $L; sleep 600; continue; fi; '
                f'{guard}'
                f'CUDA_VISIBLE_DEVICES={g} {PY} -B fdrive.py worker --cfg {RFD}/cfg.json --out {out} >> $L 2>&1 & wp=$!; echo $wp > {pf}; wait $wp; rc=$?; rm -f {pf}; '
                f'echo "$(date "+%F %T") worker rc $rc" >> $L; [ $rc -eq 0 ] && break; n=$((n+1)); sleep 20; done')
        lines.append(f'if {PY} -B site/n11remote.py canaryok --file {vf} --code-hash "$CH" --max-age {CANARY_MAX_AGE_S} > /dev/null; then win w{g} {shlex.quote(loop)}; '
                     f'else echo "REFUSED w{g}: no fresh passing canary verdict for this code ({vf}; run n11site.py canary)"; fi')
    wl = (f'cd {RFD}; while [ ! -e {out}/DONE ] && [ ! -e {out}/FAILED ]; do {PY} -B site/n11remote.py watch --out {out} --host {n["host"]} --node {n["name"]} '
          f'--pids {pids} --qnode {qn} --window {NODE_WINDOW_S}' + (f' --design {RFD}/site/design_jobs.json --skip {" ".join(skip_groups)}' if skip_groups else '') +
          f' >> {out}/logs/watch_{SITE}_{n["name"]}.log 2>&1; sleep {WATCH_S}; done')
    lines.append(f'win watch {shlex.quote(wl)}')
    big = next((x for x in TAB['nodes'] if x.get('big')), None)
    if reserve_groups and big and (n.get('big') or n['name'] == TAB['via']):   # README section 4: two refreshers (big node + via node)
        rl = (f'cd {RFD}; while [ ! -e {out}/DONE ] && [ ! -e {out}/FAILED ]; do {PY} -B site/n11remote.py reserve --out {out} --design {RFD}/site/design_jobs.json '
              f'--groups {" ".join(reserve_groups)} --host {big["host"]} >> {out}/logs/reserve_{SITE}_{n["name"]}.log 2>&1; sleep {RESERVE_S}; done')
        lines.append(f'win reserve {shlex.quote(rl)}')
    return '\n'.join(lines)


def cmd_launch(a):
    skip = TAB.get('a5000_skip_groups', [])
    nodes = [n for n in TAB['nodes'] if not a.nodes or n['name'] in a.nodes]; rc = 0
    for n in nodes:
        sc = node_script(n, [] if n.get('big') else skip, skip)
        if a.dry_run:
            print(f"### {n['name']}: {' '.join(map(shlex.quote, ssh_cmd(n)))} bash -s <<'EOF'\n{sc}\nEOF"); continue
        r = run_ssh(n, 'bash -s', inp=sc, timeout=600); log(n['name'], 'rc', r.returncode, r.stdout.strip().replace('\n', '; '), r.stderr.strip()[-300:]); rc |= r.returncode != 0
    return int(rc)


def cmd_stop(a):
    r = run_ssh(node(TAB['via']), f'touch {ROOT}/{a.remote_out}/STOP && ls -la {ROOT}/{a.remote_out}/STOP'); log(r.stdout.strip(), r.stderr.strip()); return r.returncode


# ------------------------------------------------------------------------------------------------ sync

def host_to_node():
    return {n['host']: n['name'] for n in TAB['nodes']}


def cards_table():
    p = SITE_DIR / f'cards_{SITE}.json'
    return json.loads(p.read_text()) if p.exists() else dict(nodes={})


def uuid_of(cards, nd, gpu):
    return (((cards.get('nodes', {}).get(nd) or {}).get('gpus') or {}).get(str(gpu)) or {}).get('uuid')


def active_claims(st, stale_s, done_any):
    """Real (non-mirror) claims that are alive by fdrive's rule: owner present, not released, heartbeat age <= stale_s."""
    return {j: c for j, c in st['claims'].items() if c['owner'] and not c['owner'].get(Q.MIRROR_TAG) and not c['owner'].get(Q.RESERVE_TAG) and not c['released']
            and c['age'] is not None and c['age'] <= stale_s and j not in done_any}


def card_models():
    """'<host>_g<gpu>' -> GPU model name, from cards_<site>.json and the add-on table addon_c234/cards_c234.json (read-only)."""
    m = {}
    for p in (SITE_DIR / f'cards_{SITE}.json', SITE_DIR / 'addon_c234' / 'cards_c234.json'):
        try:
            tab = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        for nd in tab.get('nodes', {}).values():
            for g, x in (nd.get('gpus') or {}).items():
                m[f"{nd.get('host')}_g{g}"] = x.get('name')
    return m


def lineage_of(R, jid, models):
    """m02: card models in the job's claim history on the remote (current claim + renamed-aside claims, no mirrors or
    reservations). 'single' = one owner; 'same_type_takeover' = several owners, one model; 'cross_type_resume' = owners of
    more than one model (a resume from the checkpoint across models is possible); 'unknown' = no or unreadable history, or
    an owner whose model is not known. The last executor is never taken as the producer of the whole run otherwise."""
    own = (R.get('lineage') or {}).get(jid)
    if not own:
        return dict(status='unknown', why='no claim history visible (scan without lineage, or claim directory gone)', owners=[])
    mods = [models.get(o.get('card')) for o in own]
    if any(o.get('unreadable') for o in own) or any(x is None for x in mods):
        st = 'unknown'
    elif len(own) == 1:
        st = 'single'
    else:
        st = 'cross_type_resume' if len(set(mods)) > 1 else 'same_type_takeover'
    return dict(status=st, owners=[dict(o, model=x) for o, x in zip(own, mods)])


def held_dir(nout):
    return Path(nout) / 'site_sync' / 'held_fails'


def nonfinite_name(j, sha):
    return f'{j}.nonfinite.{sha[:16]}.json'


def plan_sync(R, N, design, stale_s, mirror, max_fail=3, held=()):
    """held: names already in NAS OUT/site_sync/held_fails/. A remote fail record that would bring its job to >= max_fail
    fail records on the NAS is HELD (audit B1): it goes to held_fails/ with an alert, never to OUT/fail, so a remote fault can
    not make the NAS driver write FAILED; a human decides (README section 6)."""
    h2n, cards = host_to_node(), cards_table(); held = set(held)
    rec = lambda txt: json.loads(txt) if txt else {}
    pull = [j for j in sorted(R['done']) if j in design and j not in N['done'] and j in R['pred'] and rec(R['done'][j]).get('sha256')
            and nonfinite_name(j, rec(R['done'][j])['sha256']) not in held]
    push = [j for j in sorted(N['done']) if j in design and j not in R['done'] and j in N['pred'] and rec(N['done'][j]).get('sha256')]
    fails_nas, fails_rem, fails_held = {}, {}, {}
    n_nas = {}
    for name in N['fail']:
        n_nas[Q.parse_fail(name)[0]] = n_nas.get(Q.parse_fail(name)[0], 0) + 1
    for name in sorted(R['fail'], key=lambda x: R.get('fail_mtime', {}).get(x, 0)):
        r = R['fail'][name]; job, card, tok = Q.parse_fail(name)
        if card.startswith('nas-') or r is None:
            continue
        host, _, gpu = card.rpartition('_g'); nd = h2n.get(host, 'unknown'); u = uuid_of(cards, nd, gpu)
        nm = f'{job}.site-{SITE}-{nd}-{card}.{tok}.json'
        if nm in N['fail'] or nm in held:
            continue
        x = {**r, 'site': SITE, 'node': nd, 'node_ip': (node(nd)['ip'] if nd in h2n.values() else None), 'host': f'{SITE}:{nd}({host})', 'gpu': gpu,
             'card': u or f'{SITE}:{nd}:{card}', 'card_uuid': u, 'fdrive_card': r.get('card'), 'orig_name': name, 'synced_by': 'n11site'}
        if n_nas.get(job, 0) + 1 >= max_fail:
            fails_held[nm] = dict(x, held_reason=f'would be fail record {n_nas.get(job, 0) + 1} >= max_fail {max_fail} of {job} on the NAS (NAS driver would write FAILED)')
        else:
            fails_nas[nm] = x; n_nas[job] = n_nas.get(job, 0) + 1
    for name, r in N['fail'].items():
        job, card, tok = Q.parse_fail(name)
        if card.startswith('site-') or r is None:
            continue
        fails_rem[f'{job}.nas-{card}.{tok}.json'] = {**r, 'site': 'nas', 'orig_name': name, 'synced_by': 'n11site'}
    done_any = set(R['done']) | set(N['done']); mir_nas = mir_rem = None
    if mirror:
        mir_nas, mir_rem = {}, {}
        for j, c in active_claims(R, stale_s, done_any).items():
            o = c['owner']; host = o.get('host'); nd = h2n.get(host, 'unknown')
            mir_nas[j] = dict(host=f'site-{SITE}-{nd}', pid=o.get('pid'), card=f"site-{SITE}-{nd}-{o.get('card')}", token=o['token'], src=o, src_age_s=c['age'])
        for j, c in active_claims(N, stale_s, done_any).items():
            o = c['owner']
            mir_rem[j] = dict(host=f"nas-{o.get('host')}", pid=o.get('pid'), card=f"nas-{o.get('card')}", token=o['token'], src=o, src_age_s=c['age'])
    flags = {k: v for k, v in N['flags'].items() if k in ('FAILED', 'DONE')}
    return dict(pull=pull, push=push, fails_nas=fails_nas, fails_rem=fails_rem, fails_held=fails_held, mir_nas=mir_nas, mir_rem=mir_rem, flags_rem=flags)


def finite_check(path):
    """True iff the prediction has both 'm' and 'ec' and every value is finite (audit N1: a missing array fails)."""
    import numpy as np
    try:
        d = np.load(path)
        return bool(all(k in d.files for k in ('m', 'ec')) and all(np.isfinite(d[k]).all() for k in ('m', 'ec')))
    except Exception:
        return False


def is_prod_pair(a):
    """(remote production?, NAS production?) of a sync; audit M3: both or neither."""
    return os.path.normpath(a.remote_out) == PROD_REL, Path(a.nas_out).resolve() == (FD / 'OUT').resolve()


def update_attention(nout, source, items):
    """re-audit 2: NAS OUT/site_sync/ATTENTION exists iff a source (sync: held fails + quarantines; status: its alerts)
    reports something; it lists them. Removed when no source reports anything."""
    sd = Path(nout) / 'site_sync'; sd.mkdir(parents=True, exist_ok=True); Q.put_json(sd / f'attention_{source}.json', dict(t_utc=time.strftime('%F %T', time.gmtime()), items=items))
    allit = {}
    for f in sorted(sd.glob('attention_*.json')):
        try:
            it = json.loads(f.read_text())['items']
        except (OSError, ValueError, KeyError):
            continue
        if it:
            allit[f.stem[len('attention_'):]] = it
    att = sd / 'ATTENTION'
    if allit:
        t = att.with_name('.ATTENTION.tmp'); t.write_text('N11 site port needs a human (site/README.md sections 6, 11, 12):\n' + json.dumps(allit, indent=1) + '\n'); os.replace(t, att)
    elif att.exists():
        att.unlink()


def alert(nout, kind, **kw):
    sd = Path(nout) / 'site_sync'; sd.mkdir(parents=True, exist_ok=True)
    with open(sd / 'alerts.jsonl', 'a') as f:
        f.write(json.dumps(dict(t_utc=time.strftime('%F %T', time.gmtime()), kind=kind, **kw)) + '\n')
    log('ALERT', kind, json.dumps(kw)[:600])


def sync_once(a, design, stale_s, max_fail=3):
    v = node(TAB['via']); rout = f'{ROOT}/{a.remote_out}'; nout = Path(a.nas_out); h2n, cards = host_to_node(), cards_table()
    tmo = int(stale_s / 2)   # audit N6: every remote call ends well before a mirror could go stale
    r = run_ssh(v, f'cd {RFD}/site && ls cards 2>/dev/null | grep "^QUARANTINE" | sed "s/^/@Q /"; {PY} -B n11apply.py scan --out {rout} --manifest {RFD}/FREEZE_MANIFEST.json', timeout=tmo)
    if r.returncode:
        raise RuntimeError(f'remote scan rc {r.returncode}: {r.stderr[-500:]}')
    quar = [x[3:] for x in r.stdout.splitlines() if x.startswith('@Q ')]
    R = json.loads(r.stdout.strip().splitlines()[-1]); N = Q.scan(nout)
    if R.get('manifest_sha256') != Q.sha256(FD / 'FREEZE_MANIFEST.json'):   # audit M3
        raise RuntimeError(f"refusing: remote FREEZE_MANIFEST.json sha256 {R.get('manifest_sha256')} != NAS {Q.sha256(FD / 'FREEZE_MANIFEST.json')}")
    hd = held_dir(nout); hd.mkdir(parents=True, exist_ok=True); held = {f.name for f in hd.glob('*.json')}
    P = plan_sync(R, N, design, stale_s, not a.no_mirror, max_fail, held)
    nstage = SITE_DIR / f'stage_{a.tag}' / 'pull'; rstage = f'{RFD}/site/stage_{a.tag}/push'
    rep_nas = rep_rem = None
    if P['pull']:   # remote -> NAS: completed results only (done record + its pred); never jobs/, hb, ckpt, tmp
        for x in ('pred', 'done'):
            (nstage / x).mkdir(parents=True, exist_ok=True)
        fl = nstage / 'files.txt'; fl.write_text(''.join(f'pred/{j}.npz\ndone/{j}.json\n' for j in P['pull']))
        rsync(v, ['-r', '--no-times', f'--timeout={tmo // 3}', f'--files-from={fl}', f'REMOTE:{rout}/', f'{nstage}/'], timeout=tmo)
    fin = {}
    for j in P['pull']:
        fin[j] = finite_check(nstage / 'pred' / f'{j}.npz')
    ok_pull = [j for j in P['pull'] if fin[j]]
    for j in P['pull']:   # audit N1: one explicit policy -> a held fail-record equivalent + alert, once per (job, result sha256)
        if not fin[j]:
            rr = json.loads(R['done'][j]); nm = nonfinite_name(j, rr['sha256']); nd = h2n.get(rr.get('host'), 'unknown')
            Q.put_json(hd / nm, dict(job=j, kind='nonfinite or incomplete prediction (m/ec missing or not finite)', site=SITE, node=nd, host=rr.get('host'), gpu=rr.get('gpu'),
                                     card_uuid=uuid_of(cards, nd, rr.get('gpu')), remote_done_record=rr, t_utc=time.strftime('%F %T', time.gmtime()),
                                     action='NOT linked into OUT; the job stays not-done on the NAS. Human: check the card, then delete the remote done/pred of '
                                            'this job (so it reruns elsewhere) or accept; delete this file to let sync retry'))
            alert(nout, 'nonfinite_held', job=j, node=nd, gpu=rr.get('gpu'), file=str(hd / nm))
    for nm, x in P['fails_held'].items():
        Q.put_json(hd / nm, x); alert(nout, 'fail_held_max_fail', name=nm, job=x['job'] if 'job' in x else nm.split('.')[0], node=x.get('node'), reason=x['held_reason'])
    rep_nas = AP.apply(nout, nstage, dict(link=ok_pull, fails=P['fails_nas'], mirrors=P['mir_nas']))
    if P['push']:   # NAS -> remote: results the NAS has (remote workers then skip them)
        fl = SITE_DIR / f'stage_{a.tag}' / 'push_files.txt'; fl.write_text(''.join(f'pred/{j}.npz\ndone/{j}.json\n' for j in P['push']))
        run_ssh(v, f'mkdir -p {rstage}/pred {rstage}/done', timeout=tmo)
        rsync(v, ['-r', '--no-times', f'--timeout={tmo // 3}', f'--files-from={fl}', f'{nout}/', f'REMOTE:{rstage}/'], timeout=tmo)
    plan_rem = dict(link=P['push'], fails=P['fails_rem'], mirrors=P['mir_rem'], flags=P['flags_rem'])
    r = run_ssh(v, f'cd {RFD}/site && {PY} -B n11apply.py apply --out {rout} --stage {rstage}', inp=json.dumps(plan_rem), timeout=tmo)
    if r.returncode:
        raise RuntimeError(f'remote apply rc {r.returncode}: {r.stderr[-500:]}')
    rep_rem = json.loads(r.stdout.strip().splitlines()[-1])
    # site records next to the synced results (NAS OUT/site_sync/): which job came from which remote card (hostnames clash)
    sd = nout / 'site_sync'; sd.mkdir(exist_ok=True); t = time.strftime('%F %T', time.gmtime())
    ct = json.dumps(dict(site=SITE, host_to_node=h2n, cards=cards), indent=1)
    if not (sd / 'cards.json').exists() or (sd / 'cards.json').read_text() != ct:
        Q.put_json(sd / 'cards.json', json.loads(ct))
    with open(sd / 'ledger.jsonl', 'a') as f:   # audit N3: one line per job whose pred or done record sync linked or matched
        def line(j, rr, **kw):
            nd = h2n.get(rr.get('host'), 'unknown'); lin = lineage_of(R, j, models)
            return json.dumps(dict(job=j, synced_utc=t, site=SITE, node=nd, host=rr.get('host'), gpu=rr.get('gpu'), card_uuid=uuid_of(cards, nd, rr.get('gpu')),
                                   device=rr.get('device'), seconds=rr.get('seconds'), sha256=rr.get('sha256'), finite=fin.get(j),
                                   done_record_sha256=hashlib.sha256(R['done'][j].encode()).hexdigest(),
                                   executor_fields='host/gpu/device/card_uuid = the LAST executor only (fdrive done record)', lineage=lin,
                                   producer_whole_run=(dict(host=rr.get('host'), gpu=rr.get('gpu'), device=rr.get('device')) if lin['status'] == 'single' else None), **kw)) + '\n'
        models = card_models()
        for j in rep_nas['linked']:
            f.write(line(j, json.loads(R['done'][j]), linked='pred+done' if j not in rep_nas['same'] else 'done (identical pred existed)', kept='remote bytes'))
        for j in [x for x in rep_nas['same'] if x not in rep_nas['linked']]:
            f.write(line(j, json.loads(R['done'][j]), linked='nothing (identical pred and a done record existed)', kept='identical'))
        for c in rep_nas['conflict'] + rep_nas['recovered']:
            f.write(line(c['job'], json.loads(R['done'][c['job']]), linked=('the retained pred\'s OWN pending record as done' if c.get('own_pending') else 'nothing'),
                         kept=f"retained NAS pred {c['retained']['sha256']} (remote {c['incoming']['sha256']} not kept); the remote record above is NOT its producer",
                         retained_producer=c['retained'].get('producer')))
    ud = sd / 'unresolved'; ud.mkdir(exist_ok=True); new_unres = []
    for c in rep_nas['unresolved']:   # M03: once per (job, retained, incoming); no done record is written
        f = ud / f"{c['job']}.{c['retained']['sha256'][:16]}.{c['incoming']['sha256'][:16]}.json"
        if not f.exists():
            Q.put_json(f, dict(c, site=SITE, t_utc=t, action='human: inspect the retained pred (producer unknown or invalid); either move it aside '
                                                            'so the next sync links the remote result, or establish its provenance; no done record was written'))
            new_unres.append(c['job']); alert(nout, 'conflict_unresolved', job=c['job'], retained=c['retained']['sha256'], incoming=c['incoming']['sha256'], reason=c.get('reason'))
    unres_open = sorted(f.name for f in ud.glob('*.json') if not (nout / 'done' / f"{f.name.split('.')[0]}.json").exists())
    for name, items in (('conflicts.jsonl', [dict(c, site=SITE, t_utc=t) for c in rep_nas['conflict'] + rep_nas['recovered']] +
                         [dict(c, site=SITE, t_utc=t, status='unresolved') for c in rep_nas['unresolved'] if c['job'] in new_unres]),
                        ('bad.jsonl', [dict(job=j, why=w, t_utc=t) for j, w in rep_nas['bad']])):
        if items:
            with open(sd / name, 'a') as f:
                f.write(''.join(json.dumps(x) + '\n' for x in items))
    s = dict(t_utc=t, remote_done=len(R['done']), nas_done=len(N['done']), pulled=len(rep_nas['linked']), pull_same=len(rep_nas['same']), pushed=len(rep_rem['linked']),
             conflicts=len(rep_nas['conflict']) + len(rep_rem['conflict']), recovered_own=len(rep_nas['recovered']) + len(rep_rem.get('recovered', [])),
             unresolved_open=unres_open, unresolved_remote=[c['job'] for c in rep_rem.get('unresolved', [])], nonfinite=[j for j in P['pull'] if not fin[j]], bad=rep_nas['bad'] + rep_rem['bad'],
             fails_to_nas=rep_nas['fails'], fails_to_remote=rep_rem['fails'], fails_held_new=sorted(P['fails_held']), held_total=len(list(hd.glob('*.json'))),
             mirrors_nas=dict(new=len(rep_nas['mirror_new']), refresh=len(rep_nas['mirror_refresh']), release=len(rep_nas['mirror_release']), blocked=rep_nas['mirror_blocked']),
             mirrors_remote=dict(new=len(rep_rem['mirror_new']), refresh=len(rep_rem['mirror_refresh']), release=len(rep_rem['mirror_release']), blocked=rep_rem['mirror_blocked']),
             remote_flags=list(R['flags']), flags_to_remote=rep_rem['flags'],
             remote_active=sorted(active_claims(R, stale_s, set())), nas_active=sorted(active_claims(N, stale_s, set())))
    s['remote_quarantines'] = quar
    update_attention(nout, 'sync', [f'held fail record: {x}' for x in sorted(f.name for f in hd.glob('*.json'))] + [f'remote quarantine: {x}' for x in quar] +
                     [f'unresolved result conflict (no done record): {x}' for x in unres_open] + [f'unresolved result conflict on the REMOTE OUT: {x}' for x in s['unresolved_remote']])
    Q.put_json(sd / 'last_sync.json', s); log('sync', json.dumps(s)[:1500]); return s


def cmd_sync(a):
    rp, np_ = is_prod_pair(a)
    if rp != np_:
        raise SystemExit(f'refusing: remote OUT production={rp} but NAS OUT production={np_} (audit M3: both production or both scratch)')
    if rp and Path(a.cfg).resolve() != (FD / 'cfg.json').resolve():
        raise SystemExit('refusing: a production sync uses the production cfg.json')
    F = fdrive(); cfg = F.load_cfg(a.cfg); design = {j['id'] for j in F.jobs(cfg)}; stale_s = cfg['jobs']['stale_s']; max_fail = cfg['jobs']['max_fail']
    if a.loop and a.loop * 2 > stale_s:
        raise SystemExit(f'--loop {a.loop} s: must be < stale_s/2 = {stale_s / 2:.0f} s so mirrors stay fresh')
    while True:
        try:
            sync_once(a, design, stale_s, max_fail)
        except Exception as e:   # network / ssh: retry next round (mirrors age out after stale_s and the other site takes over)
            log('sync error:', repr(e)[:1500])
            if not a.loop:
                return 1
        if not a.loop:
            return 0
        time.sleep(a.loop)


def cmd_status(a):
    v = node(TAB['via']); rout = f'{ROOT}/{a.remote_out}'; alerts = []
    r = run_ssh(v, f'cd {RFD} && CUDA_VISIBLE_DEVICES= {PY} -B fdrive.py list --out {rout} | head -40; echo "fail records: $(ls {rout}/fail 2>/dev/null | wc -l)"; '
                   f'ls {RFD}/site/cards/ | grep QUARANTINE || echo "no quarantine"')
    print('REMOTE', r.stdout, r.stderr[-300:])
    if 'QUARANTINE' in r.stdout:
        alerts.append('remote card/node quarantine present (see above)')
    skip = TAB.get('a5000_skip_groups', []); big = next((x for x in TAB['nodes'] if x.get('big')), None)
    if skip and big:   # audit M1: reserved jobs left but no worker on the big node
        others = sorted({g for g in json.loads((SITE_DIR / 'design_jobs.json').read_text())['jobs'].values()} - set(skip))
        r1 = run_ssh(v, f'{PY} -B {RFD}/site/n11remote.py left --out {rout} --design {RFD}/site/design_jobs.json --skip {" ".join(others)}')
        try:
            left_big = json.loads(r1.stdout.strip().splitlines()[-1])['left_outside_skip']
        except (ValueError, IndexError, KeyError):
            left_big = None
        r2 = run_ssh(big, f'pgrep -u $(id -u) -f "[f]drive.py worker --cfg {RFD}/cfg.json --out {RFD}/OUT" | wc -l; tmux list-windows -t {TAB["tmux"]} -F "#{{window_name}}" 2>/dev/null | tr "\\n" " "')
        print(f'{"/".join(skip)} not done: {left_big}; {big["name"]} fdrive workers alive + windows: {r2.stdout.strip()}')
        try:
            nw = int(r2.stdout.split()[0])
        except (ValueError, IndexError):
            nw = 0
        if left_big and nw == 0:
            alerts.append(f'ALERT: {left_big} {"/".join(skip)} jobs not done but no fdrive worker alive on {big["name"]}')
    sd = Path(a.nas_out) / 'site_sync'; ls = sd / 'last_sync.json'; held = sorted(f.name for f in (sd / 'held_fails').glob('*.json')) if (sd / 'held_fails').is_dir() else []
    if held:
        alerts.append(f'ALERT: {len(held)} held fail records in {sd / "held_fails"}: {held[:5]}')
    if (sd / 'alerts.jsonl').exists():
        print('RECENT SYNC ALERTS', ''.join((sd / 'alerts.jsonl').read_text().splitlines(True)[-10:]))
    print('LAST SYNC', ls.read_text() if ls.exists() else 'none')
    print('ALERTS', json.dumps(alerts, indent=1) if alerts else 'none'); update_attention(a.nas_out, 'status', alerts); return 1 if alerts else 0


def cmd_clear_failed(a):
    """Human-run (audit N5). FIRST resolve the fail records that caused FAILED (README section 12): a job with >= max_fail
    fail records on the NAS makes the driver write FAILED again at once. Then this renames NAS OUT/FAILED and remote
    OUT/FAILED to FAILED.cleared_<utc> together. Then restart ONLY the NAS driver window (tmux fdrive:driver, the exact
    command of run_all.sh's driver window; NOT bash run_all.sh, which would also start NAS workers while N13 runs) and re-run
    n11site.py launch (remote windows that ended on FAILED)."""
    if not a.confirm:
        raise SystemExit('clear-failed: add --confirm (human decision; see README section 6)')
    rp, np_ = is_prod_pair(a)
    if rp != np_:
        raise SystemExit('refusing: remote and NAS OUT must both be production or both scratch')
    t = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()); nf = Path(a.nas_out) / 'FAILED'
    if nf.exists():
        os.rename(nf, nf.with_name(f'FAILED.cleared_{t}')); log('NAS', nf, '->', f'FAILED.cleared_{t}')
    r = run_ssh(node(TAB['via']), f'f={ROOT}/{a.remote_out}/FAILED; [ -e $f ] && mv $f $f.cleared_{t} && echo "remote $f -> FAILED.cleared_{t}" || echo "remote: no FAILED"')
    log(r.stdout.strip(), r.stderr.strip()[-300:])
    alert(a.nas_out, 'failed_cleared', by='n11site clear-failed --confirm', t=t)
    print('next: restart ONLY the NAS driver window (README section 12; not run_all.sh), then n11site.py launch'); return 0


# ------------------------------------------------------------------------------------------------ canary

def cmd_canary(a):
    """Per node: every idle card runs canary.py in parallel (fdrive.run_job, scratch OUT, stop_after); then verdicts:
    pass iff the run passed locally, python/torch/cuda/cudnn/numpy equal the NAS versions (driver recorded only), and the
    state hash equals that of the majority of the cards of the same model (silent-fault check; a model with one card is
    judged on the local criteria). Verdicts -> site/cards/CANARY_<site>_<node>_g<g>.json on both sides."""
    loc = subprocess.run([sys.executable, '-B', str(SITE_DIR / 'canary.py'), '--node', 'nas', '--gpu', '-', '--write', '/dev/null', '--versions-only'],
                         capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES='', H2H_DEVICE='cpu'))
    nas_v = json.loads(loc.stdout.strip().splitlines()[-1])['versions']; recs = {}; vdir = SITE_DIR / 'cards_verdicts'; vdir.mkdir(exist_ok=True)
    nodes = [n for n in TAB['nodes'] if not a.nodes or n['name'] in a.nodes]
    for n in nodes:
        sc = [f'cd {RFD}/site', 'export CUDA_DEVICE_ORDER=PCI_BUS_ID', f'mkdir -p cards canary']
        for g in n['gpus']:
            rf = f'cards/canary_rec_{SITE}_{n["name"]}_g{g}.json'
            sc.append(f'if nvidia-smi -i {g} --query-compute-apps=pid --format=csv,noheader | grep -q .; then echo \'{{"node": "{n["name"]}", "gpu": "{g}", "busy": true}}\' > {rf}; '
                      f'else (CUDA_VISIBLE_DEVICES={g} {PY} -B canary.py --node {n["name"]} --gpu {g} --write {rf} --blocks {a.blocks} > canary/log_{n["name"]}_g{g}.txt 2>&1) & fi')
        sc += ['wait', 'for f in ' + ' '.join(f'cards/canary_rec_{SITE}_{n["name"]}_g{g}.json' for g in n['gpus']) + '; do echo "@@$f"; cat $f; echo; done']
        if a.dry_run:
            print(f'### {n["name"]}\n' + '\n'.join(sc)); continue
        r = run_ssh(n, 'bash -s', inp='\n'.join(sc), timeout=1800)
        for chunk in r.stdout.split('@@')[1:]:
            name, _, body = chunk.partition('\n')
            try:
                x = json.loads(body.strip()); recs[(n['name'], str(x['gpu']))] = x
            except ValueError:
                log(n['name'], 'unreadable canary record', name, body[:200])
        log(n['name'], 'canary rc', r.returncode, r.stderr.strip()[-300:])
    if a.dry_run:
        return 0
    by_model = {}
    for k, x in recs.items():
        if x.get('passed_local'):
            by_model.setdefault(x.get('device'), []).append(x['state_sha256'])
    out = {}
    for (nd, g), x in sorted(recs.items()):
        why = []
        if x.get('busy'):
            why.append('card busy (not tested)')
        elif not x.get('passed_local'):
            why.append(f"local failure: {x.get('error') or 'not finite / incomplete'}")
        else:
            for k in ('python', 'torch', 'cuda', 'cudnn', 'numpy', 'cudnn_benchmark', 'tf32_conv', 'tf32_matmul'):
                if x['versions'].get(k) != nas_v.get(k):
                    why.append(f"{k} {x['versions'].get(k)} != NAS {nas_v.get(k)}")
            hs = by_model.get(x.get('device'), [])
            maj = max(set(hs), key=hs.count) if hs else None
            if len(hs) >= 2 and (hs.count(maj) * 2 <= len(hs) or x['state_sha256'] != maj):
                why.append(f"state hash differs from the majority of {x.get('device')} cards ({hs.count(maj)}/{len(hs)} agree)")
        v = dict(site=SITE, node=nd, gpu=g, pass_=not why, why=why, code_hash=x.get('code_hash'), nas_versions=nas_v, record=x, t_utc=time.strftime('%F %T', time.gmtime()))
        v['pass'] = v.pop('pass_'); f = vdir / f'CANARY_{SITE}_{nd}_g{g}.json'; f.write_text(json.dumps(v, indent=1)); out[f'{nd}_g{g}'] = (v['pass'], why[:2])
    files = sorted(str(f) for f in vdir.glob(f'CANARY_{SITE}_*.json'))
    if files:
        rsync(node(TAB['via']), ['-r', '--no-times', *files, f'REMOTE:{RFD}/site/cards/'])   # mtime = now on the server: freshness
    print(json.dumps(out, indent=1)); return 0 if all(p for p, _ in out.values()) else 1


# ------------------------------------------------------------------------------------------------ pairs

def cmd_pairs(a):
    """Paired A5000-vs-A6000 check (not part of production): rerun chosen DONE jobs on a card of the other model into the
    scratch OUT site/pairs/OUT_<node> (cfg = cfg.json + only_jobs: non-production, same RNG labels), then --compare: sha256
    and window <m^2>, loop area A (fdrive.Rep) of the rerun vs the NAS production result."""
    pd = SITE_DIR / 'pairs'; pd.mkdir(exist_ok=True); n = node(a.node); rel = f'studies/factorial_drive/site/pairs/OUT_{n["name"]}'
    if a.compare:
        import numpy as np
        F = fdrive(); cfg = F.load_cfg(); P = F.protocols(cfg); J = {j['id']: j for j in F.jobs(cfg)}; fetched = pd / f'fetched_{n["name"]}'; fetched.mkdir(exist_ok=True)
        rsync(node(TAB['via']), ['-r', '--no-times', f'REMOTE:{ROOT}/{rel}/pred/', f'{fetched}/'])
        res = {}
        for f in sorted(fetched.glob('*.npz')):
            j = J[f.stem]; nasf = FD / 'OUT' / j['file']
            if a.jobs and f.stem not in a.jobs or not nasf.exists():
                continue
            p = P[j['protocol']]; x, y = F.Rep(dict(np.load(f)), p), F.Rep(dict(np.load(nasf)), p)
            res[f.stem] = dict(sha_equal=Q.sha256(f) == Q.sha256(nasf), rerun_A=float(x.A), nas_A=float(y.A), rel_dA=float(x.A / y.A - 1), rerun_m2w=float(x.m2w), nas_m2w=float(y.m2w),
                               nas_device=json.loads((FD / 'OUT' / 'done' / f'{f.stem}.json').read_text()).get('device'))
        (pd / f'compare_{n["name"]}.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1)); return 0
    if not a.jobs:
        raise SystemExit('pairs: --jobs ID .. (done jobs, preferably run on the other card model)')
    c = json.loads((FD / 'cfg.json').read_text())
    F = fdrive(); groups = sorted({j['group'] for j in F.jobs(F.load_cfg()) if j['id'] in a.jobs})
    c.update(only_jobs=list(a.jobs), groups=groups, global_ledger=f'{ROOT}/{rel}/GLOBAL_LEDGER_UNUSED.txt', pairs_note='n11site pairs: non-production rerun (README section 11)')
    cf = pd / f'cfg_pairs_{n["name"]}.json'; cf.write_text(json.dumps(c, indent=1))
    cmd = (f'cd {RFD} && mkdir -p {ROOT}/{rel} site/pairs && (nvidia-smi -i {a.gpu} --query-compute-apps=pid --format=csv,noheader | grep -q . && echo BUSY || '
           f'{{ CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={a.gpu} setsid nohup {PY} -B fdrive.py worker --cfg site/pairs/{cf.name} --out {ROOT}/{rel} '
           f'> {ROOT}/{rel}.worker.log 2>&1 < /dev/null & echo "started pid $!"; }})')
    if a.dry_run:
        print('rsync', cf, f'-> {RFD}/site/pairs/'); print(f'ssh {n["name"]}:', cmd); return 0
    run_ssh(node(TAB['via']), f'mkdir -p {RFD}/site/pairs'); rsync(node(TAB['via']), ['-r', str(cf), f'REMOTE:{RFD}/site/pairs/'])
    r = run_ssh(n, cmd, timeout=300); log(r.stdout.strip(), r.stderr.strip()[-300:]); return 0


# ------------------------------------------------------------------------------------------------ eta

def cmd_eta(a):
    """List scheduling in the design order (as fdrive workers claim: group order, calibration first, longest first) on
    the remote cards (+ optional NAS A6000 cards), with job cost = bench.json A6000 s/step x blocks x (measured s/step on
    the card type / measured s/step on nodeD A6000) per (group, structure, L)."""
    import numpy as np
    F = fdrive(); cfg = F.load_cfg(); bench = F._bench(F.PROD_OUT); J = F.jobs(cfg, bench)
    A5, A6 = json.loads(Path(a.a5000).read_text())['types'], json.loads(Path(a.a6000).read_text())['types']
    skip = set() if a.no_skip else set(TAB.get('a5000_skip_groups', [])); ratios = {}
    for k in A5:
        if 's_per_step' in A5[k] and 's_per_step' in A6.get(k, {}):
            ratios[k] = A5[k]['s_per_step'] / A6[k]['s_per_step']
    r_all = float(np.median(list(ratios.values())))
    cards = [('A5000', i) for i in range(sum(len(n['gpus']) for n in TAB['nodes'] if not n.get('big')))] + \
            [('A6000', i) for i in range(sum(len(n['gpus']) for n in TAB['nodes'] if n.get('big')) + a.nas_gpus)]
    load = [0.] * len(cards); fin = {}; per = {}
    for j in J:
        k = f"{j['group']}:{F.struct_key(j['model']['spec'], j['L'])}"; c6 = j['cost']; c5 = c6 * ratios.get(k, r_all)
        ok = [i for i, c in enumerate(cards) if not (c[0] == 'A5000' and (j['group'] in skip or 'oom' in A5.get(k, {})))]
        i = min(ok, key=lambda i: load[i] + (c5 if cards[i][0] == 'A5000' else c6)); load[i] += c5 if cards[i][0] == 'A5000' else c6
        fin[j['group']] = max(fin.get(j['group'], 0.), load[i] / 3600); per.setdefault(cards[i][0], 0.); per[cards[i][0]] += (c5 if cards[i][0] == 'A5000' else c6) / 3600
    res = dict(a5000_skip_groups=sorted(skip), cards={t: sum(1 for c in cards if c[0] == t) for t in ('A5000', 'A6000')}, a5000_over_a6000_median=r_all,
               ratio_range=[min(ratios.values()), max(ratios.values())], card_h=per, makespan_h=max(load) / 3600, group_complete_h=fin,
               a6000_gpu_h_bench=sum(j['cost'] for j in J) / 3600, note='compute only (no I/O, sync latency, busy-card waits, G1 jobs); nodeD A6000 s/step taken = bench.json')
    print(json.dumps(res, indent=1)); return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['copylist', 'push', 'cards', 'launch', 'sync', 'stop', 'status', 'eta', 'canary', 'clear-failed', 'pairs'])
    ap.add_argument('--confirm', action='store_true'); ap.add_argument('--blocks', type=int, default=60); ap.add_argument('--jobs', nargs='*')
    ap.add_argument('--node'); ap.add_argument('--gpu'); ap.add_argument('--compare', action='store_true')
    ap.add_argument('--dry-run', action='store_true'); ap.add_argument('--nodes', nargs='*'); ap.add_argument('--loop', type=int, default=0)
    ap.add_argument('--no-mirror', action='store_true'); ap.add_argument('--remote-out', default=PROD_REL); ap.add_argument('--nas-out', default=str(FD / 'OUT'))
    ap.add_argument('--cfg', default=str(FD / 'cfg.json')); ap.add_argument('--tag', default='prod')
    ap.add_argument('--a5000'); ap.add_argument('--a6000'); ap.add_argument('--nas-gpus', type=int, default=0); ap.add_argument('--no-skip', action='store_true')
    a = ap.parse_args(argv)
    if a.cmd in ('sync', 'clear-failed') and a.tag == 'prod' and (a.remote_out != PROD_REL or Path(a.nas_out).resolve() != (FD / 'OUT').resolve()):
        raise SystemExit('a test sync (non-production --remote-out / --nas-out) needs its own --tag')
    return dict(copylist=cmd_copylist, push=cmd_push, cards=cmd_cards, launch=cmd_launch, sync=cmd_sync, stop=cmd_stop, status=cmd_status, eta=cmd_eta,
                canary=cmd_canary, pairs=cmd_pairs, **{'clear-failed': cmd_clear_failed})[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
