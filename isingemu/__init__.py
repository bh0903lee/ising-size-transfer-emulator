"""Path and import bootstrap for the study code.

`use(study)` puts the study's ordered folder list at the front of `sys.path`. `path(rel)` resolves a file inside the
package. `data_path(rel)` resolves a file below the data root: `$ISEMU_DATA`, else `<repo>/data/store`, else
`<repo>/results` when `data/store` is absent. `work_path(rel)` is a scratch location (`$ISEMU_WORK`, default a folder
in the system temp dir) for scripts without an output argument."""
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent

if os.environ.get('ISEMU_DEVICE'):
    for _k in ('H2H_DEVICE', 'DZ_DEVICE'):
        os.environ.setdefault(_k, os.environ['ISEMU_DEVICE'])

_CHAIN = ['studies/driven_protocols', 'studies/temperature_gradient', 'studies/matched_comparison', 'lib']

STUDIES = {
    'matched_comparison': ['studies/matched_comparison', 'lib'],
    'temperature_gradient': ['studies/temperature_gradient', 'studies/matched_comparison', 'lib'],
    'driven_protocols': list(_CHAIN),
    'driven_protocols_j2': ['studies/driven_protocols_j2'] + _CHAIN,
    'baseline_tdgl': ['studies/baseline_tdgl'] + _CHAIN,
    'learned_backbones': ['studies/learned_backbones'] + _CHAIN,
    'potts': ['studies/potts'] + _CHAIN,
    'driven_correlation_length': ['studies/driven_correlation_length', 'studies/learned_backbones'] + _CHAIN,
    'dynamic_exponents': ['studies/dynamic_exponents', 'lib'],
    'structure_objective_factorial': ['studies/structure_objective_factorial', 'lib'],
    'amortized_family': ['studies/amortized_family', 'lib'],
    'pilot_output_structure': ['studies/pilot_output_structure', 'lib'],
    'pilot_large_size': ['studies/pilot_large_size', 'lib'],
    'pilot_stationarity_penalty': ['studies/pilot_stationarity_penalty', 'lib'],
    'pilot_exact_enumeration': ['studies/pilot_exact_enumeration', 'lib'],
    'pilot_unseen_observables': ['studies/pilot_unseen_observables', 'lib'],
    'diag_calibration': ['lib/legacy_core', 'lib'],
    'diag_model_zoo': ['reference/diag_model_zoo', 'reference/diag_model_zoo/power', 'lib/legacy_core', 'lib'],
    'diag_quench': ['reference/diag_quench', 'lib/legacy_core', 'lib'],
    'diag_tc_precision': ['reference/diag_tc_precision', 'lib/legacy_core', 'lib'],
    'diag_relaxation_modes': ['reference/diag_relaxation_modes', 'lib/legacy_core', 'lib'],
    'diag_single': ['reference/diag_single', 'reference/diag_tc_precision', 'lib/legacy_core', 'lib'],
    'baseline_phi6': ['reference/baseline_phi6'] + _CHAIN,
}


def path(rel=''):
    return ROOT / rel


def data_root():
    """$ISEMU_DATA if set; else <repo>/data/store if it exists; else <repo>/results (the files shipped in the
    repository, same layout)."""
    if os.environ.get('ISEMU_DATA'):
        return Path(os.environ['ISEMU_DATA'])
    store = REPO / 'data' / 'store'
    return store if store.is_dir() else REPO / 'results'


def data_path(rel=''):
    return data_root() / rel


def work_path(rel=''):
    return Path(os.environ.get('ISEMU_WORK') or Path(tempfile.gettempdir()) / 'isingemu_work') / rel


def _names(folder):
    out = {}
    for p in sorted(folder.iterdir()):
        if p.suffix == '.py' and p.stem.isidentifier():
            out[p.stem] = p.resolve()
        elif p.is_dir() and (p / '__init__.py').exists():
            out[p.name] = (p / '__init__.py').resolve()
    return out


def use(study):
    """Put the folders of `study` at the front of sys.path (first entry first). If all of them are already on the path,
    the order is left unchanged, so a dependency calling use() for its own study cannot demote the calling study."""
    if study not in STUDIES:
        raise KeyError(f'unknown study {study!r}; known: {sorted(STUDIES)}')
    folders = [(ROOT / f).resolve() for f in STUDIES[study]]
    expected = {}
    for f in folders:
        for name, file in _names(f).items():
            expected.setdefault(name, file)
    for name, file in expected.items():
        mod = sys.modules.get(name)
        got = getattr(mod, '__file__', None) if mod is not None else None
        if got is not None and Path(got).resolve() != file:
            raise ImportError(f'module {name!r} already imported from {got}; study {study!r} needs {file}')
    if all(str(f) in sys.path for f in folders):
        return folders  # already active (e.g. a dependency module calling use() inside a larger study): keep the order
    for f in reversed(folders):
        s = str(f)
        while s in sys.path:
            sys.path.remove(s)
        sys.path.insert(0, s)
    return folders
