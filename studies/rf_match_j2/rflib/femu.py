"""The N13 emulator family (fmodel.FEmu inside the frozen h2hlib FieldEmu) as an mlb model family 'femu'.

The N13 study (studies/drive_structure/dstr.py, factory_of) trains every emulator structure as
    FieldEmu(fmodel.FEmu(hist, rf, ar, [hidden, rf_mode, depth]))        built on the CPU, then moved to DEV
with the frozen h2hlib.kernels.{train_candidate, select_and_train, rollout_val_score} and the I5 selection settings of the
contract run (method emu_s1). FEmuKernel is exactly that object (it IS a FieldEmu, its only submodule is the FEmu), with
the constructor signature mlb's factory needs (mlblib.models.build(arch): FAMILIES[family](**kwargs).to(DEV), kwargs
including noise). So under mlb the model, its initial weights (torch.manual_seed(seed) before the factory, in the frozen
train_candidate), the input map (FieldEmu.raw: ys, h2hlib tfeat, vis, known, stage one-hot), the Z2 symmetrisation
(FieldEmu.forward), the staged sampler and likelihood (Staged) are those of N13 and of the RF5 emulator of I5 / N7.
FieldEmu.raw calls emu.net directly, so FEmu's own temperature feature is never used (same as dstr and I5).

Restrictions (refused, not silently changed):
  * noise must be 0 (the emulator recipe has no training-noise axis; mlb passes noise=<grid level>);
  * hist must be 1 (main model H1; the mlb rollout engines are the hist-1 emulator branch);
  * fwd_chunk is an mlb execution option that FieldEmu does not implement: production configs set it to 0 (rf_mlb.check_rf)
    and forward refuses any other value.
"""
import importlib.util
import sys

from h2hlib.kernels import FieldEmu

from . import FMODEL_PY

_NAME = 'rf_match_fmodel'
if _NAME in sys.modules:
    fmodel = sys.modules[_NAME]
else:   # import by path (no sys.path entry for studies/factorial), as dstr.py does
    _spec = importlib.util.spec_from_file_location(_NAME, FMODEL_PY)
    fmodel = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(fmodel); sys.modules[_NAME] = fmodel


class FEmuKernel(FieldEmu):
    family = 'femu'
    fwd_chunk = 0

    def __init__(s, rf, ar=4, hist=1, hidden=64, rf_mode='depth', depth=4, noise=0.):
        if float(noise) != 0.:
            raise ValueError('femu: the emulator recipe has no training noise (noise must be 0)')
        if int(hist) != 1:
            raise ValueError('femu: hist must be 1 (H1)')
        super().__init__(fmodel.FEmu(hist=int(hist), rf=int(rf), ar=int(ar), hidden=int(hidden), rf_mode=rf_mode, depth=int(depth)))
        s.noise = 0.; s.rf = int(rf); s.hidden = int(hidden); s.rf_mode = rf_mode; s.depth = int(depth)

    @property
    def n_params(s):
        return sum(p.numel() for p in s.parameters())

    @property
    def radius(s):
        """Chebyshev receptive radius of one stage on the coarse lattice ((rf - 1) / 2 for the 'depth' layout)."""
        return (s.rf - 1) // 2

    def forward(s, ys, T, vis=None, known=None, stg=None):
        if int(s.fwd_chunk or 0) != 0:
            raise RuntimeError('femu: fwd_chunk must be 0 (FieldEmu has no chunked forward)')
        return super().forward(ys, T, vis, known, stg)

    def arch(s):
        return dict(family='femu', rf=s.rf, ar=s.ar, hist=s.hist, hidden=s.hidden, rf_mode=s.rf_mode, depth=s.depth, noise=s.noise)
