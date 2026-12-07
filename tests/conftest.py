"""Make ``src/`` importable when running the test suite from a checkout.

If the package is installed (``pip install -e .``) this is a no-op.
"""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
