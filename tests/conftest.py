"""Test-wide setup.

The tests import the engine as ``backtest_engine.*``, so the repository root
(the parent of the package) has to be on the path regardless of where pytest
was invoked from. Matplotlib is pinned to Agg so the report tests never try
to open a window.
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")

REPO_ROOT = os.path.dirname(
	os.path.dirname(
		os.path.dirname(os.path.abspath(__file__))
	)
)

if REPO_ROOT not in sys.path:
	sys.path.insert(0, REPO_ROOT)
