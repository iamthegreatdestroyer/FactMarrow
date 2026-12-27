import sys
from pathlib import Path

# Ensure the repo root (parent of the factmarrow_mvp package) is importable
# regardless of where pytest is invoked from.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
