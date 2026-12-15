"""G1 backbone_j2_potts: MPNN and dilated-ResNet backbones on the J2 contracts and the Potts contract.

Everything numerical is REUSED by read-only import; nothing outside this folder is modified:
  studies/ml_baselines  mlb.py (stages select / build / i9roll / lock / score), mlblib.models (DilResKernel, MPNNKernel)
  studies/potts         pottslib.{emu, sim, select, rollout, contract, guard, protoreuse}, potts_proto.{sizes_of, burn_of}
  studies/headtohead    h2h.effective_cfg, h2hlib.{kernels, lock, score}
  studies/protocol      proto.{errors, cycles_report} (through mlb / pottslib.protoreuse)
Modules here
  truthguard  audit hook: production stages cannot open reference (truth / score) files of any study
  pmodels     Potts versions of the two backbones (PottsEmu interface, body = the unchanged mlblib body)
  jq          small file-system job queue (plan / worker / status)
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
NEXT = HERE.parent
REPO = NEXT.parent
# Every path of G1 is relative to the repository root REPO (= the folder that holds studies/). The frozen code
# (ml_baselines, potts, headtohead, protocol) finds its siblings from its own file location, so a COPY of the repository
# at another root works as long as the layout below the root is kept (PLAN.md section 14). P3_REPO, if set, must name
# the root this code actually lives in (a guard against running the code of one copy with the data of another).
if os.environ.get('P3_REPO') and Path(os.environ['P3_REPO']).resolve() != REPO:
    raise RuntimeError(f"P3_REPO={os.environ['P3_REPO']} is not the repository root of this code ({REPO})")
MLB = NEXT / 'ml_baselines'
POTTS = NEXT / 'potts'
H2H = NEXT / 'headtohead'
PROTO = NEXT / 'protocol'


SITE_FILE = REPO / 'G1_SITE.json'


def site_info():
    """The site of this repository copy: $REPO/G1_SITE.json (written when a production copy is set up, PLAN.md section 14;
    keys site, node_table) or {'site': 'nas'} if absent. Hostnames are NOT used to identify a site (they repeat across
    sites)."""
    if SITE_FILE.exists():
        import json
        d = json.loads(SITE_FILE.read_text())
        if not d.get('site') or d['site'] == 'nas':
            raise RuntimeError(f'{SITE_FILE}: a copy needs its own site name (not "nas")')
        return d
    return dict(site='nas')


def site():
    return site_info()['site']


def rel(p):
    """Path relative to REPO (for job commands and records that must be valid in every copy)."""
    return os.path.relpath(Path(p).resolve(), REPO)


def _add(p):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def use_mlb():
    """ml_baselines on sys.path; importing mlblib adds the frozen headtohead / protocol / inhomog folders."""
    _add(MLB)
    import mlblib  # noqa: F401
    return mlblib


def use_potts():
    """potts on sys.path; importing pottslib adds the frozen headtohead folder."""
    _add(POTTS)
    import pottslib  # noqa: F401
    return pottslib
