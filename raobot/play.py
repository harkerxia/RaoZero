"""Play against a trained network in AverageJoe's window, under the old move priority the BC games used.

Usage: python -m raobot.play checkpoints/bc_short/bc.eqx [--grid-size 20] [--player 0|1] [--speed 1]
"""
import os
import sys
from pathlib import Path

# Quiet console; must be set before jax / pygame load. Set them in the shell to override.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")  # XLA's C++ diagnostics (driver version, kernel autotuning)
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")  # pygame's startup banner
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")  # the window has no sound; WSL has no ALSA card, so ALSA errors

import jax
import jax.numpy as jnp

from raobot import ROOT, bc

from evals import eval_human
from evals.agent import Agent
from networks.common import decode_action

OPENING = 24  # ticks spent waiting at the start, as in raobot.convert


def choose(network, obs, mask, temporal):
    logits, _, _ = network._forward(obs, mask, temporal)
    return decode_action(select(logits, obs), bc.PAD)


def _target(x):
    """x at the cell each of the 8 moves (4 directions, full then half) of every cell lands on."""
    return jnp.stack([jnp.roll(x, 1, 0), jnp.roll(x, -1, 0), jnp.roll(x, 1, 1), jnp.roll(x, -1, 1)] * 2)


def _send(army):
    return jnp.stack([army - 1] * 4 + [army // 2] * 4)


def blocked(obs):
    """(9 * GC,) actions never taken, in training as in play: a hit that does not take a neutral castle or an enemy
    cell of 3 or less, and pass in every slot but the first (all slots pass alike; BC only learned slot 0)."""
    army = obs[0].astype(jnp.float32)  # training stores observations in bfloat16
    castle, small_enemy = obs[7] * obs[9] > 0, (obs[11] > 0) & (army <= 3)
    hopeless = (_target(castle) | _target(small_enemy)) & ~(_send(army) > _target(army))
    return jnp.concatenate([hopeless.reshape(-1), jnp.arange(bc.GC) > 0])


def select(logits, obs):
    """Move index: capture a visible enemy general when that works now; never take a `blocked` action; in the opening
    pass only when P(pass) > 0.8 (plain argmax passes far too often: PASS is one slot, while a change of army is
    spread over dozens); after the opening never pass while a move is left (MeltedToast often paused a tick or two
    after losing an army, a human habit the bot copied). Otherwise the most likely move."""
    army, own = obs[0], obs[10]
    general = obs[6] * obs[11] > 0  # a visible enemy general
    logits = jnp.where(blocked(obs), -1e9, logits)
    moves = logits[:8 * bc.GC]
    send = _send(army)
    capture = (moves.reshape(8, bc.PAD, bc.PAD) > -1e8) & (own > 0) & _target(general) & (send > _target(army))
    p_pass = jnp.exp(jax.nn.logsumexp(jax.nn.log_softmax(logits)[8 * bc.GC:]))
    opening = obs[14, 0, 0] < OPENING  # channel 14: tick
    index = jnp.where((opening & (p_pass > 0.8)) | ~(moves > -1e8).any(), 8 * bc.GC, moves.argmax())
    return jnp.where(capture.any(), jnp.where(capture, send, -1).argmax(), index)


def main():
    model = Path(sys.argv[1]).resolve()
    sys.argv = [sys.argv[0], str(model), "--config", str(bc.CONFIG)] + sys.argv[2:]

    load, make_env = Agent.load, eval_human._make_env

    def load_agent(*args):
        agent = load(*args)
        agent.greedy_fn = choose
        return agent

    def old_rules_env(cfg):
        env = make_env(cfg)
        env.legacy_move_priority = True
        return env

    Agent.load, eval_human._make_env = load_agent, old_rules_env
    (ROOT / "checkpoints").mkdir(exist_ok=True)
    os.chdir(ROOT / "checkpoints")  # the window saves game logs in the current directory
    eval_human.main()


if __name__ == "__main__":
    main()
