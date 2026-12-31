from __future__ import annotations

import sys
from pathlib import Path

# Ensure the backend directory is importable when pytest is launched
# through either the console script or python -m pytest on Windows.
BACKEND_ROOT = Path(__file__).resolve().parents[1]
backend_path = str(BACKEND_ROOT)
if backend_path not in sys.path:
    sys.path.insert(0, backend_path)
