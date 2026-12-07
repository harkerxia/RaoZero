"""The engine version is fixed; replay and current-game rules are separate choices."""
from types import MappingProxyType

REPLAY = MappingProxyType(dict(legacy_move_priority=True, general_trade=False))
CURRENT = MappingProxyType(dict(legacy_move_priority=False, general_trade=True))


def for_name(name):
    return {"current": CURRENT, "replay": REPLAY}[name]
