"""Regression checks for dependency ownership, rules, imports and launch defaults."""
import json
from pathlib import Path
import subprocess
import sys

import pytest

from raobot.settings import ROOT, ENGINE, CONFIG, PAD, BC_MODEL, DEFAULT_MODEL


def fresh(code):
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    return json.loads(result.stdout)


def test_package_and_protocol_imports_do_not_activate_ml_or_modify_paths():
    result = fresh("import sys,json; before=list(sys.path); import raobot,raobot.remote.protocol; "
                   "print(json.dumps([before==sys.path,'jax' in sys.modules,'generals' in sys.modules]))")
    assert result == [True, False, False]


@pytest.mark.parametrize("module", ["bc", "ppo", "evaluate", "remote.online", "policy"])
def test_headless_imports_use_one_engine_without_loading_gui(module):
    result = fresh(f"import importlib,sys,json; importlib.import_module('raobot.{module}'); import generals; "
                   "print(json.dumps([generals.__file__,'pygame' in sys.modules,"
                   "'evals.eval_human' in sys.modules]))")
    assert Path(result[0]).resolve().parent == ENGINE / "generals"
    assert result[1:] == [False, False]


def test_other_preloaded_engine_is_rejected():
    from types import SimpleNamespace
    from raobot.upstream import activate
    from unittest.mock import patch
    with patch.dict(sys.modules, {"generals": SimpleNamespace(__file__="/other/generals/__init__.py")}):
        with pytest.raises(ImportError, match="another checkout"):
            activate()


def test_local_play_rules_are_current_by_default_and_replay_is_explicit():
    from raobot.play import make_env
    from config import Config
    cfg = Config.from_yaml(str(CONFIG))
    cfg.eval_grid_size = 20
    current = make_env(cfg)
    replay = make_env(cfg, "replay")
    assert not current.legacy_move_priority and current.general_trade
    assert replay.legacy_move_priority and not replay.general_trade
    assert current.pad_to == replay.pad_to == PAD


def test_ppo_uses_the_same_current_rules():
    from raobot.ppo import config, make_env
    env = make_env(config())
    assert not env.legacy_move_priority and env.general_trade


@pytest.mark.parametrize("args,room,queue,model", [
    (["--games", "1"], "raozero", False, DEFAULT_MODEL),
    (["1"], "raozero", False, DEFAULT_MODEL),
    (["test-room", "1"], "test-room", False, DEFAULT_MODEL),
    (["--1v1", "1"], None, True, DEFAULT_MODEL),
    (["test-room", "--bc", "1"], "test-room", False, BC_MODEL),
    (["--1v1", "1", "--bc"], None, True, BC_MODEL),
    (["--lobby", "test-room", "--games", "1", "--bc"], "test-room", False, BC_MODEL),
])
def test_shell_and_python_launch_arguments_share_defaults(args, room, queue, model):
    from raobot.remote.online import parse_args
    got = parse_args(args)
    assert (got.lobby, got.queue, got.games, Path(got.model)) == (room, queue, 1, model)


def test_networking_is_owned_by_the_project():
    from raobot.remote.client import Client
    from raobot.remote.protocol import Protocol
    from raobot.remote.state import GeneralsIOstate
    assert Client.__module__ == "raobot.remote.client"
    assert GeneralsIOstate.__module__ == "raobot.remote.state"
    assert not (ENGINE / "generals/remote").exists()
    assert Client.join_1v1_queue is Protocol.join_1v1_queue
