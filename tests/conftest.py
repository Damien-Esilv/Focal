from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Before any import of Focal: tests must never use the real data folder (its cache is emptied when
# the tests end), nor be stopped by the automatic shutdown, which believes the interface was closed.
os.environ.setdefault("FOCAL_DATA_DIR", tempfile.mkdtemp(prefix="focal-tests-"))
os.environ.setdefault("FOCAL_NO_AUTO_SHUTDOWN", "1")
