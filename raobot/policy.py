"""Shared action masks and deployment choices, without GUI or training imports."""
from raobot.settings import PAD, GC, OPENING
from raobot.upstream import activate

activate()

import jax
import jax.numpy as jnp
from networks.common import decode_action


def choose(network, obs, mask, temporal):
    logits, _, _ = network._forward(obs, mask, temporal)
    return decode_action(select(logits, obs), PAD)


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
    return jnp.concatenate([hopeless.reshape(-1), jnp.arange(GC) > 0])


def select(logits, obs):
    """Move index: capture a visible enemy general when that works now; never take a `blocked` action; in the opening
    pass only when P(pass) > 0.8 (plain argmax passes far too often: PASS is one slot, while a change of army is
    spread over dozens); after the opening never pass while a move is left (MeltedToast often paused a tick or two
    after losing an army, a human habit the bot copied). Otherwise the most likely move."""
    army, own = obs[0], obs[10]
    general = obs[6] * obs[11] > 0  # a visible enemy general
    logits = jnp.where(blocked(obs), -1e9, logits)
    moves = logits[:8 * GC]
    send = _send(army)
    capture = (moves.reshape(8, PAD, PAD) > -1e8) & (own > 0) & _target(general) & (send > _target(army))
    p_pass = jnp.exp(jax.nn.logsumexp(jax.nn.log_softmax(logits)[8 * GC:]))
    opening = obs[14, 0, 0] < OPENING  # channel 14: tick
    index = jnp.where((opening & (p_pass > 0.8)) | ~(moves > -1e8).any(), 8 * GC, moves.argmax())
    return jnp.where(capture.any(), jnp.where(capture, send, -1).argmax(), index)
