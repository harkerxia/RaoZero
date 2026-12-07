"""Load the project's selected engine and AverageJoe explicitly."""
import sys
from pathlib import Path

from raobot.settings import ENGINE, AVERAGE_JOE


def activate():
    """Load only the selected engine and AverageJoe; reject an already imported different copy."""
    for name, directory in (("generals", ENGINE), ("networks", AVERAGE_JOE),
                            ("config", AVERAGE_JOE), ("train", AVERAGE_JOE)):
        module = sys.modules.get(name)
        if module is not None and not Path(module.__file__).resolve().is_relative_to(directory):
            raise ImportError(f"{name} was loaded from another checkout; start a fresh Python process")
    for directory in (ENGINE, ENGINE / "paper/validation", AVERAGE_JOE):
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing pinned dependency: {directory}")
        path = str(directory)
        if path not in sys.path:
            sys.path.insert(0, path)
