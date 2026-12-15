"""Tests of the ML baselines.

Most tests are operational tests with tiny CPU fixtures (exec.device = 'cpu') and CPU worker processes, so this
package runs the test process on the CPU unless H2H_DEVICE is set. H2H_DEVICE=cuda runs the GPU-only tests and skips
the CPU operational tests. MLB_LONG_TESTS=1 also runs the long process tests (several minutes on the CPU)."""
import os

os.environ.setdefault('H2H_DEVICE', 'cpu')
