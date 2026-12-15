"""N11 add-on: fdrive workers on the cluster nodes c2-c4 (glibc 2.27) next to the running site port (site/README.md).
ZERO-IMPACT RULE: imports site/n11site.py and n11remote.py READ-ONLY and overrides, in memory only, the python (wrapper) and
the libcuda link for the c2-c4 node scripts. It never edits a file the running windows / sync / reserve / NAS driver use,
never touches their tmux sessions, and writes only NEW files: site/addon_c234/* (NAS and remote), canary records and
verdicts named CANARY_nodeE_c{2,3,4}_g*.json / canary_rec_nodeE_c{2,3,4}_g*.json in the remote site/cards/, the remote
link dir <root>/libcuda_link_c234, and (at launch) tmux session n11 on c2-c4 with the same windows as n11site launch.
Run on NAS nodeA with the eoh python:

  python -B addon.py push                      copy site/addon_c234/ to the remote copy (only this directory)
  python -B addon.py check                     wrapper freezecheck + code hash on each node, shared-NFS / server-clock check vs c1
  python -B addon.py cards                     nvidia-smi UUID table of c2-c4 -> addon_c234/cards_c234.json (+ pushed)
  python -B addon.py canary [--nodes c2 ..]    site/canary.py (unchanged) through the wrapper on every idle card -> verdicts
  python -B addon.py launch [--nodes ..] [--dry-run]   tmux n11 on c2-c4: worker windows (canary-gated) + watch
"""
import argparse, copy, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import n11site as T  # noqa: E402  (read-only: functions and constants; nothing on disk is changed)
Q = T.Q
ADD = json.loads((HERE / 'nodes_c234.json').read_text())
RADD = f'{T.RFD}/site/addon_c234'
FILES = ['addon.py', 'python_c234', 'nodes_c234.json', 'README.md', 'cards_c234.json']
assert not ({n['name'] for n in ADD['nodes']} & {n['name'] for n in T.TAB['nodes']}), 'node names must be new'
assert not ({n['host'] for n in ADD['nodes']} & {n['host'] for n in T.TAB['nodes']}), 'hostnames must not clash with site nodes'


def nodes(a):
    return [n for n in ADD['nodes'] if not a.nodes or n['name'] in a.nodes]


def cmd_push(a):
    v = T.node(T.TAB['via']); T.run_ssh(v, f'mkdir -p {RADD}')
    T.rsync(v, ['-a', *[str(HERE / f) for f in FILES if (HERE / f).exists()], f'REMOTE:{RADD}/'])
    r = T.run_ssh(v, f'ls -la {RADD}'); T.log(r.stdout.strip()); return 0


def cmd_check(a):
    """Per node: hostname, wrapper python runs fdrive freezecheck ('freeze ok'), code hash equals the one on the via node
    (c1, normal python), and the NFS server clock seen from the node equals the one seen from c1 (same file server)."""
    v = T.node(T.TAB['via']); probe = f'{RADD}/clock_probe'
    code = (f"import os,sys; sys.path.insert(0,'{T.RFD}/site'); import n11remote as Q; from pathlib import Path; p=Path('{probe}'); "
            f"print('NOW', Q.server_now(p), 'CH', Q.code_hash('{T.ROOT}'))")
    ref = T.run_ssh(v, f"{T.PY} -B -c \"{code}\""); ok = True; res = {}
    rnow, rch = float(ref.stdout.split()[1]), ref.stdout.split()[3]
    for n in nodes(a):
        r = T.run_ssh(n, f'hostname; cd {T.RFD} && CUDA_VISIBLE_DEVICES= {ADD["py"]} -B fdrive.py freezecheck --cfg {T.RFD}/cfg.json | tail -1; '
                         f"{ADD['py']} -B -c \"{code}\"; df -P /home/user | tail -1", timeout=600)
        L = r.stdout.strip().splitlines()
        try:
            now_line = next(x for x in L if x.startswith('NOW')).split()
            x = dict(hostname=L[0], freeze=L[1], code_hash_equal=now_line[3] == rch, server_clock_minus_c1_s=round(float(now_line[1]) - rnow, 1), nfs=L[-1].split()[0])
        except (StopIteration, IndexError, ValueError):
            x = dict(error=(r.stdout + r.stderr)[-500:])
        x['ok'] = x.get('hostname') == n['host'] and x.get('freeze', '').startswith('freeze ok') and x.get('code_hash_equal') and x.get('nfs') in ('nodeE:/home', '198.51.100.254:/home')   # nodeE = 198.51.100.254 (c3 mounts by IP; same inode as c1)
        res[n['name']] = x; ok &= bool(x['ok'])
    print(json.dumps(dict(c1_code_hash=rch, nodes=res), indent=1)); return 0 if ok else 1


def cmd_cards(a):
    tab = {}
    for n in nodes(a):
        r = T.run_ssh(n, 'hostname; nvidia-smi --query-gpu=index,uuid,name,memory.total,driver_version --format=csv,noheader', timeout=300)
        L = r.stdout.strip().splitlines(); g = {}
        for ln in L[1:]:
            i, u, nm, mem, drv = [x.strip() for x in ln.split(',')]
            g[i] = dict(uuid=u, name=nm, memory=mem, driver=drv)
        tab[n['name']] = dict(host=L[0].strip() if L else None, ip=n['ip'], gpus=g)
    rec = dict(site=T.SITE, t_utc=time.strftime('%F %T', time.gmtime()), host_to_node={n['host']: n['name'] for n in ADD['nodes']}, nodes=tab,
               note='add-on nodes c2-c4. The running sync (site/nodes.json) does not know them: its ledger, fail copies and mirrors label '
                    'them node "unknown" with host nodeB/3/4 (unique within site nodeE); this table maps host -> node -> card UUID.')
    (HERE / 'cards_c234.json').write_text(json.dumps(rec, indent=1)); print(json.dumps({k: {i: v['uuid'] for i, v in t['gpus'].items()} for k, t in tab.items()}, indent=1))
    T.rsync(T.node(T.TAB['via']), ['-a', str(HERE / 'cards_c234.json'), f'REMOTE:{RADD}/']); return 0


def cmd_canary(a):
    """As n11site canary (same canary.py, same pass rule) for c2-c4 through the wrapper. Majority hash per card model over
    the new records AND the existing site verdicts (read-only). Verdicts: addon_c234/cards_verdicts/, pushed to the remote
    site/cards/ under the new node names only."""
    loc = subprocess.run([sys.executable, '-B', str(T.SITE_DIR / 'canary.py'), '--node', 'nas', '--gpu', '-', '--write', '/dev/null', '--versions-only'],
                         capture_output=True, text=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES='', H2H_DEVICE='cpu'))
    nas_v = json.loads(loc.stdout.strip().splitlines()[-1])['versions']; recs = {}
    for n in nodes(a):
        sc = [f'cd {T.RFD}/site', 'export CUDA_DEVICE_ORDER=PCI_BUS_ID', 'mkdir -p cards canary']
        for g in n['gpus']:
            rf = f'cards/canary_rec_{T.SITE}_{n["name"]}_g{g}.json'
            sc.append(f'if nvidia-smi -i {g} --query-compute-apps=pid --format=csv,noheader | grep -q .; then echo \'{{"node": "{n["name"]}", "gpu": "{g}", "busy": true}}\' > {rf}; '
                      f'else (CUDA_VISIBLE_DEVICES={g} {ADD["py"]} -B canary.py --node {n["name"]} --gpu {g} --write {rf} --blocks {a.blocks} > canary/log_{n["name"]}_g{g}.txt 2>&1) & fi')
        sc += ['wait', 'for f in ' + ' '.join(f'cards/canary_rec_{T.SITE}_{n["name"]}_g{g}.json' for g in n['gpus']) + '; do echo "@@$f"; cat $f; echo; done']
        if a.dry_run:
            print(f'### {n["name"]}\n' + '\n'.join(sc)); continue
        r = T.run_ssh(n, 'bash -s', inp='\n'.join(sc), timeout=1800)
        for chunk in r.stdout.split('@@')[1:]:
            _, _, body = chunk.partition('\n')
            try:
                x = json.loads(body.strip()); recs[(n['name'], str(x['gpu']))] = x
            except ValueError:
                T.log(n['name'], 'unreadable canary record', body[:200])
        T.log(n['name'], 'canary rc', r.returncode, r.stderr.strip()[-300:])
    if a.dry_run:
        return 0
    by_model = {}
    for f in sorted((T.SITE_DIR / 'cards_verdicts').glob(f'CANARY_{T.SITE}_*.json')):   # existing verdicts, read-only
        v = json.loads(f.read_text())
        if v.get('pass'):
            by_model.setdefault(v['record'].get('device'), []).append(v['record']['state_sha256'])
    for x in recs.values():
        if x.get('passed_local'):
            by_model.setdefault(x.get('device'), []).append(x['state_sha256'])
    vdir = HERE / 'cards_verdicts'; vdir.mkdir(exist_ok=True); out = {}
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
            hs = by_model.get(x.get('device'), []); maj = max(set(hs), key=hs.count) if hs else None
            if len(hs) >= 2 and (hs.count(maj) * 2 <= len(hs) or x['state_sha256'] != maj):
                why.append(f"state hash differs from the majority of {x.get('device')} cards ({hs.count(maj)}/{len(hs)} agree)")
        v = dict(site=T.SITE, node=nd, gpu=g, why=why, code_hash=x.get('code_hash'), nas_versions=nas_v, record=x, t_utc=time.strftime('%F %T', time.gmtime()),
                 addon='c234 (python wrapper)')
        v['pass'] = not why; f = vdir / f'CANARY_{T.SITE}_{nd}_g{g}.json'; f.write_text(json.dumps(v, indent=1)); out[f'{nd}_g{g}'] = (v['pass'], why[:2])
    names = {n['name'] for n in ADD['nodes']}
    files = sorted(str(f) for f in vdir.glob(f'CANARY_{T.SITE}_*.json') if f.name.split('_')[2] in names)
    if files:
        T.rsync(T.node(T.TAB['via']), ['-r', '--no-times', *files, f'REMOTE:{T.RFD}/site/cards/'])
    print(json.dumps(out, indent=1)); return 0 if all(p for p, _ in out.values()) else 1


def script_for(n):
    """n11site.node_script for an add-on node with, in memory only, PY = the wrapper and libcuda target / link dir of
    nodes_c234.json (the shared <root>/libcuda_link is not touched). Same windows and guards as n11site launch: worker loop
    (STOP/FAILED/DONE, card and node quarantine, cardcheck, busy-card wait, left guard for tier2_big, pid files), canary
    gate, watch window (node quarantine, tier2_big claim stop, idle stop)."""
    py0, tab0 = T.PY, T.TAB
    try:
        T.PY = ADD['py']; T.TAB = copy.deepcopy(tab0); T.TAB['libcuda_target'] = ADD['libcuda_target']
        skip = T.TAB.get('a5000_skip_groups', [])
        sc = T.node_script(n, skip, skip)
    finally:
        T.PY, T.TAB = py0, tab0
    old = f'{T.ROOT}/libcuda_link'
    sc = sc.replace(old + ' ', ADD['libcuda_dir'] + ' ').replace(old + '/', ADD['libcuda_dir'] + '/').replace(old + ';', ADD['libcuda_dir'] + ';')
    assert old + ' ' not in sc and old + '/' not in sc and old + ';' not in sc and 'win reserve' not in sc and T.PY not in sc
    return sc


def cmd_launch(a):
    rc = 0
    for n in nodes(a):
        sc = script_for(n)
        if a.dry_run:
            print(f"### {n['name']}: {' '.join(T.ssh_cmd(n))} bash -s <<'EOF'\n{sc}\nEOF"); continue
        r = T.run_ssh(n, 'bash -s', inp=sc, timeout=600); T.log(n['name'], 'rc', r.returncode, r.stdout.strip().replace('\n', '; '), r.stderr.strip()[-300:]); rc |= r.returncode != 0
    return int(rc)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['push', 'check', 'cards', 'canary', 'launch']); ap.add_argument('--nodes', nargs='*')
    ap.add_argument('--dry-run', action='store_true'); ap.add_argument('--blocks', type=int, default=60)
    a = ap.parse_args(argv)
    return dict(push=cmd_push, check=cmd_check, cards=cmd_cards, canary=cmd_canary, launch=cmd_launch)[a.cmd](a)


if __name__ == '__main__':
    sys.exit(main())
