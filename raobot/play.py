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


def choose(network, obs, mask, temporal):
    logits, _, _ = network._forward(obs, mask, temporal)
    return decode_action(select(logits, obs), bc.PAD)


def select(logits, obs):
    """Move index: capture a visible enemy general when that works now; never hit a neutral castle that does not
    fall; otherwise pass only when P(pass) > 0.8 (user's choice: after the opening a pass is rarely right), else the
    most likely move.
    Plain argmax passes far too often: PASS is one slot, while a change of army is spread over dozens."""
    army, own, opp = obs[0], obs[10], obs[11]
    general, castle = obs[6] * opp > 0, obs[7] * obs[9] > 0  # visible: enemy general, neutral castle
    target = lambda x: jnp.stack([jnp.roll(x, 1, 0), jnp.roll(x, -1, 0), jnp.roll(x, 1, 1), jnp.roll(x, -1, 1)] * 2)
    send = jnp.stack([army - 1] * 4 + [army // 2] * 4)
    moves = logits[:8 * bc.GC].reshape(8, bc.PAD, bc.PAD)
    legal, beats = moves > -1e8, send > target(army)
    capture = legal & (own > 0) & target(general) & beats
    moves = jnp.where(target(castle) & ~beats, -1e9, moves).reshape(-1)
    passes = logits[8 * bc.GC:]
    p_pass = jnp.exp(jax.nn.logsumexp(jax.nn.log_softmax(jnp.concatenate([moves, passes]))[8 * bc.GC:]))
    index = jnp.where(p_pass > 0.8, 8 * bc.GC, moves.argmax())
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
