"""Import paths of the frozen code this folder uses (import only, never edited)."""
import sys
from pathlib import Path

LK = Path(__file__).resolve().parents[1]            # studies/local_kernel
NEXT = LK.parent
P3 = NEXT.parent
H2H = NEXT / 'headtohead'
DXI = NEXT / 'driven_xi'
for p in (H2H,):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
