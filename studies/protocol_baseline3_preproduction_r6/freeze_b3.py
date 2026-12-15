"""Preparatory smoke freeze only; NEVER creates a GO or authorizes production."""
import argparse
import json
import warnings
from pathlib import Path
from b3 import source_files,HERE,ROOT
from b3_guard import sha


def inventory():
    files=source_files()+sorted(HERE.glob('*.json'))+sorted(HERE.glob('*.md'))+sorted(HERE.glob('*.sh'))
    return sorted(set(p for p in files if p.name!='FREEZE_MANIFEST.json'))


def check():
    m=json.loads((HERE/'FREEZE_MANIFEST.json').read_text())
    if m['scope']!='SMOKE_ONLY' or m['production_authorized'] is not False:
        raise RuntimeError('invalid scope')
    bad=[p for p,h in m['files'].items() if not (ROOT/p).is_file() or sha(ROOT/p)!=h]
    current={str(p.relative_to(ROOT)) for p in inventory()}
    if current != set(m['inventory']): bad.append('source/config listing changed')
    if bad: warnings.warn(f'freeze changed (code / config hashes are not enforced in the released code): {bad}')
    return dict(ok=not bad,scope=m['scope'],production_authorized=False,files=len(m['files']))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('command',choices=['write','check']);ap.add_argument('--audit',nargs='+')
    a=ap.parse_args()
    if a.command=='check':
        print(json.dumps(check()));return
    man=HERE/'FREEZE_MANIFEST.json'
    if man.exists(): raise FileExistsError('preserve existing freeze')
    if not a.audit: raise ValueError('independent audit reports required')
    audits=[Path(x).resolve() for x in a.audit]
    for p in audits:
        if not p.is_relative_to(ROOT) or not p.is_file(): raise ValueError('invalid audit path')
    files=inventory()
    rec=dict(scope='SMOKE_ONLY',production_authorized=False,scientific_qualification='NOT_ESTABLISHED',
             note='Preparation snapshot, NOT an orchestrator freeze_check_cmd or production GO.',
             inventory=[str(p.relative_to(ROOT)) for p in files],
             files={str(p.relative_to(ROOT)):sha(p) for p in files+audits})
    with man.open('x') as f: json.dump(rec,f,indent=2)
    print(json.dumps(check()))

if __name__=='__main__': main()
