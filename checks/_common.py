"""Shared helpers of the check scripts: result root, gzip-aware JSON loading, the paper's printed numbers."""
import gzip
import json
import math
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('ISEMU_DATA_ROOT', REPO / 'results'))
OUT = Path(os.environ.get('ISEMU_CHECK_OUT', REPO / 'checks' / 'out'))


def load(rel):
    """JSON file below the data root; falls back to <rel>.gz."""
    p = ROOT / rel
    if not p.exists() and Path(str(p) + '.gz').exists():
        with gzip.open(str(p) + '.gz', 'rt', encoding='utf-8') as f:
            return json.load(f)
    return json.loads(p.read_text())


PAPER = json.loads((REPO / 'results' / 'paper_numbers.json').read_text())


def paper_keys(x, rel=1e-9):
    """Keys of the paper's numbers whose unrounded value equals x."""
    if not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x):
        return []
    return [k for k, e in PAPER.items() if isinstance(e['value'], (int, float)) and not isinstance(e['value'], bool)
            and abs(e['value'] - x) <= rel * max(1.0, abs(x))]


def report(label, x):
    ks = paper_keys(x)
    print(f'{label:58s} {x:+.4f}   ' + (f'in paper: {ks[0]} = {PAPER[ks[0]]["text"]}' if ks else ''))
    return ks


def plt():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as p
    OUT.mkdir(parents=True, exist_ok=True)
    return p


# names used in result files -> names used in the paper
NAMES = {'emu': 'emulator (AR4-RF5), seed 1', 'emu_s1': 'emulator, seed 1', 'emu_s2': 'emulator, seed 2', 'emu_s3': 'emulator, seed 3',
         'm3': '18-parameter kernel', 'm3c4': '22-parameter kernel', 'relax': 'relaxation model', 'fss_t': 'time-resolved FSS',
         'gpfss': 'equilibrium FSS', 'm4': 'dynamic scaling', 'tdgl': 'TDGL model', 'truth': 'reference (direct simulation)',
         'sa': 'L^-2 rescaling of the L = 24 run', 'two': 'constant plus L^-2', 'cross': 'crossover form',
         'mpnn_s1': 'MPNN, seed 1', 'mpnn_s2': 'MPNN, seed 2', 'mpnn_s3': 'MPNN, seed 3', 'dilres_s1': 'dilated ResNet, seed 1'}
