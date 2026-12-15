"""Import paths of the frozen code N18 uses (import only, never edited): h2hlib (studies/headtohead), the N16 modules
lk, lk_worker, lk_dxi, lk_post, lk_pair and lklib (studies/local_kernel), dxi (studies/driven_xi, reached
through lk_dxi). Every path is derived from this file's location, so the folder works unchanged in a copy of the
repository (e.g. nodeC:~/copy18) as long as the relative layout is kept."""
import sys
from pathlib import Path

PW = Path(__file__).resolve().parents[1]            # studies/prior_work
NEXT = PW.parent
P3 = NEXT.parent
H2H = NEXT / 'headtohead'
LK = NEXT / 'local_kernel'
DXI = NEXT / 'driven_xi'
for p in (H2H, LK):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
