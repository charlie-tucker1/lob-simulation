# Author: Claude Code, 2026-12-01
"""Put this experiment's copy of the package first on the path (the project root holds the untouched one)."""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
for name in [m for m in sys.modules if m == "lobzip" or m.startswith("lobzip.")]:
    del sys.modules[name]
