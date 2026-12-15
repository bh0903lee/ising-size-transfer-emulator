"""Read-only import of the frozen I9 code (studies/protocol/proto.py, unchanged). Only system-independent functions are
re-exported; every one of them sees per-chain series m [nrec, B] (it uses m ** 2) and ec, or a Contract-like object with
the h2hlib interface (sizes, eq_cells with tau_m2 / tau_closed). Ising-specific functions of proto.py (run_protocol,
ec_eq_fn, stage_*) are NOT used; their Potts versions are in pottslib.rollout and potts_proto.py."""
import sys

from . import PROTO

if str(PROTO) not in sys.path:
    sys.path.insert(0, str(PROTO))
import proto  # noqa: E402

schedule = proto.schedule
cycle_areas = proto.cycle_areas
periodic_test = proto.periodic_test
cycles_report = proto.cycles_report
fit_tau = proto.fit_tau
relax_predict = proto.relax_predict
fss_t_predict = proto.fss_t_predict
errors = proto.errors
total_sweeps = proto.total_sweeps
PERIODIC = proto.PERIODIC
