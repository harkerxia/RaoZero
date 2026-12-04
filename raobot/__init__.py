"""raobot: the RaoZero project's code. Importing this package puts the upstream code on sys.path.

Human replays use the old alternating move priority, so the simulator must be the
`generals-bots-legacy` copy (9a9c1eb), not the installed master version.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in ("generals-bots-legacy", "generals-bots-legacy/paper/validation", "AverageJoe"):
    sys.path.insert(0, str(ROOT / "third_party" / p))
