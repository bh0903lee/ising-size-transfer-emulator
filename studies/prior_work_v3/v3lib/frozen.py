"""Import paths of the FROZEN code this folder uses (import only, never edited): studies/prior_work (pw, pwlib.*)
and, through pwlib.frozen, studies/headtohead (h2hlib) and studies/local_kernel (lk, lklib). Paths are derived
from this file's location, so a repository copy (nodeC:~/mirror) works unchanged if the relative layout is kept."""
import sys
from pathlib import Path

V3 = Path(__file__).resolve().parents[1]            # studies/prior_work_v3
NEXT = V3.parent
P3 = NEXT.parent
PW = NEXT / 'prior_work'
if str(PW) not in sys.path:
    sys.path.insert(0, str(PW))
from pwlib import frozen as _pwf  # noqa: E402,F401  (adds headtohead and local_kernel)
