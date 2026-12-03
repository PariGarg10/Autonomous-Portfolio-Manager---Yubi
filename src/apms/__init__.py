"""Autonomous Portfolio Management System (Yubi challenge, problem 5)."""

import os as _os

# The linear algebra here is on 20x20 matrices: BLAS threading only adds overhead,
# and with one process per scenario it oversubscribes the CPU. Must run before numpy loads.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_var, "1")

__version__ = "1.0.0"
