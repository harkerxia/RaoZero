"""Shared paths and model settings. Importing this module does not load JAX or upstream code."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "third_party/generals-bot"
AVERAGE_JOE = ROOT / "third_party/AverageJoe"
CONFIG = AVERAGE_JOE / "configs/custom/L_7d_gae90.yaml"
PAD = 24
GC = PAD * PAD
OPENING = 24
BC_MODEL = ROOT / "checkpoints/bc/bc_long3/bc.eqx"
PPO_MODEL = ROOT / "checkpoints/ppo/ppo1/best.eqx"
DEFAULT_MODEL = PPO_MODEL
DEFAULT_LOBBY = "raozero"
ALLOW_BOT = True
PUBLIC_ENDPOINT = "https://ws.generals.io/"
BOT_ENDPOINT = "https://botws.generals.io/"


def credential(name):
    """Read a credential from the environment, then the local, git-ignored .env."""
    if name in os.environ:
        return os.environ[name]
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            key, _, value = line.partition("=")
            if key.strip() == name:
                return value.strip()
    raise SystemExit(f"Set {name} in the environment or the project .env")
