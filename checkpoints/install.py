#!/usr/bin/env python
"""Verify the released checkpoints against SHA256SUMS and copy them to the paths where the studies read them.

  python checkpoints/install.py            verify, then copy checkpoints/<study>/<...>/pred/net_*  ->  studies/<study>/<...>/pred/
  python checkpoints/install.py --check    verify only
  python checkpoints/install.py --results  also copy the processed results (results/studies/..., *.gz decompressed) to the
                                           same places below studies/, so that stages and unit tests that read earlier
                                           outputs (contracts' metadata, effective configurations, selections, scores) find them

Checkpoints: the emulator AR4-RF5 (model seeds 1-3, `net_emu_s<k>.pt`) and the 18- and 22-parameter kernels
(`net_m3.pt`, `net_m3c4.pt`) trained on NN datasets 1-3 (`headtohead/MAIN_OUT/s0-s2`) and J2 = 0.5 datasets 1-3
(`protocol_j2/C_OUT/s0-s2`), and the Potts emulator (`potts/MAIN_OUT_eq`), each with its provenance manifest.
They are plain state dicts (`torch.load(path, weights_only=True)` works). Existing different files are not overwritten.
"""
import gzip
import hashlib
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent / 'studies'


def main():
    bad, todo = [], []
    for line in (HERE / 'SHA256SUMS').read_text().splitlines():
        digest, rel = line.split(maxsplit=1)
        src = HERE / rel
        if hashlib.sha256(src.read_bytes()).hexdigest() != digest:
            bad.append(rel)
        todo.append((src, STUDIES / rel, digest))
    if bad:
        sys.exit(f'sha256 mismatch: {bad}')
    print(f'{len(todo)} files verified')
    if '--check' in sys.argv:
        return
    n = 0
    for src, dst, digest in todo:
        if dst.exists():
            if hashlib.sha256(dst.read_bytes()).hexdigest() != digest:
                print(f'kept existing different file: {dst.relative_to(STUDIES.parent)}')
            continue
        dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst); n += 1
    print(f'{n} files copied below studies/')
    if '--results' in sys.argv:
        res = HERE.parent / 'results' / 'studies'; n = 0
        for src in sorted(p for p in res.rglob('*') if p.is_file()):
            rel = src.relative_to(res)
            dst = STUDIES / (str(rel)[:-3] if src.suffix == '.gz' else rel)
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(gzip.decompress(src.read_bytes()) if src.suffix == '.gz' else src.read_bytes()); n += 1
        print(f'{n} result files copied below studies/')


if __name__ == '__main__':
    main()
