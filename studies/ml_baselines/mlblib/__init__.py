"""ML baselines for I5/I9 (studies/ml_baselines). Puts the FROZEN headtohead and protocol folders on sys.path
(read-only imports; nothing in them is modified)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
NEXT = HERE.parent
H2H = NEXT / 'headtohead'
PROTO = NEXT / 'protocol'
for p in (H2H, PROTO, NEXT / 'inhomog'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
