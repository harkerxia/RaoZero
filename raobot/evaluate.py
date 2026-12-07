"""Games on the validation maps under the new rules (generals.io's, general trades on), for PPO checkpoints.

Side A is under test, side B is the opponent: a network (choosing as online: raobot.policy.select) or a rule bot from
generals-bots. Every map is played twice, A as player 0 and as player 1. Stats are A's, counted while the game runs.

Usage: python -m raobot.evaluate A.eqx [--vs B.eqx | --vs expander | --vs hunter] [--maps 64] [--ticks 1200]
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from raobot.upstream import activate

activate()

import argparse
import json
from collections import deque

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from raobot.settings import PAD, CONFIG, BC_MODEL
from raobot import bc
from raobot.policy import blocked, select
from raobot.rules import CURRENT

from evals.agent import Agent
from generals.agents import ExpanderAgent, HunterAgent
from generals.core import game
from generals.core.action import compute_valid_move_mask
from networks import obs_to_array
from networks.common import decode_action

BC = BC_MODEL
D = ((-1, 0), (1, 0), (0, -1), (0, 1))


def val_maps(n):
    """The first n validation maps (24 x 24, padded with mountains, as BC trained on them)."""
    games, _ = bc.load_games(["meltedtoast"], True)
    return np.asarray(games["grids"][:n], np.int32)


def distances(grids):
    """(2 * n, 24, 24) walking distance from player 0's general for games 0..n-1, player 1's for n..2n-1."""
    out = []
    for p in (0, 1):
        for g in grids:
            d = np.full(g.shape, 99, np.int32)
            start = tuple(np.argwhere(g == p + 1)[0])
            d[start] = 0
            q = deque([start])
            while q:
                r, c = q.popleft()
                for dr, dc in D:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < g.shape[0] and 0 <= nc < g.shape[1] and g[nr, nc] != -2 and d[nr, nc] > d[r, c] + 1:
                        d[nr, nc] = d[r, c] + 1
                        q.append((nr, nc))
            out.append(d)
    return jnp.asarray(np.stack(out))


def load(path):
    return Agent.load(str(path), str(CONFIG))


def _logits(net, aug, mask, temporal):
    return jnp.where(blocked(aug), -1e9, net._forward(aug, mask, temporal)[0])


def _act(side, aug, mask, temporal, obs, key):
    if isinstance(side, eqx.Module):
        return decode_action(select(_logits(side, aug, mask, temporal), aug), PAD)
    return side.act(obs, key)


@eqx.filter_jit
def _play(a, b, ref, augment, init_memory, grids, dist, key, ticks):
    n = grids.shape[0]
    games = jnp.concatenate([grids, grids])
    seat = jnp.concatenate([jnp.zeros(n, jnp.int32), jnp.ones(n, jnp.int32)])  # A's player index
    states = jax.vmap(game.create_initial_state)(games)
    memory = jax.tree.map(lambda x: jnp.broadcast_to(x, (2 * n, 2) + x.shape), init_memory)
    pick = lambda x, s: jax.vmap(lambda xi, si: jax.tree.map(lambda y: y[si], xi))(x, s)  # per game, player s

    def observe(state, mem):
        obs = jax.vmap(game.get_observation, (None, 0))(state, jnp.arange(2))
        arr = jax.vmap(obs_to_array)(obs)
        mask = jax.vmap(lambda o: compute_valid_move_mask(o.armies, o.owned_cells, o.mountains))(obs)
        aug, mem = jax.vmap(augment)(arr, mem)
        temporal = jnp.stack([mem.opponent_army_history, mem.opponent_land_history], 1)
        return obs, aug, mask, temporal, mem

    zero = jnp.zeros(2 * n)
    stats0 = dict(moves=zero, new=zero, back=zero, danger=zero, ticks=zero, kl=zero, entropy=zero,
                  land50=zero, land100=zero,
                  opp50=zero, opp100=zero, end=jnp.full(2 * n, ticks, jnp.float32))

    def tick(carry, key):
        states, memory, prev, s = carry
        obs, aug, mask, temporal, memory = jax.vmap(observe)(states, memory)
        side_a = [pick(x, seat) for x in (obs, aug, mask, temporal)]
        side_b = [pick(x, 1 - seat) for x in (obs, aug, mask, temporal)]
        ka, kb = jr.split(key)
        act_a = jax.vmap(lambda o, g, m, t, k: _act(a, g, m, t, o, k))(*side_a, jr.split(ka, 2 * n))
        act_b = jax.vmap(lambda o, g, m, t, k: _act(b, g, m, t, o, k))(*side_b, jr.split(kb, 2 * n))
        actions = jnp.where((seat == 0)[:, None, None], jnp.stack([act_a, act_b], 1), jnp.stack([act_b, act_a], 1))

        live = (states.winner < 0).astype(jnp.float32)
        o = side_a[0]
        own, opp, army = o.owned_cells, o.opponent_cells, o.armies
        moved = act_a[:, 0] == 0
        r, c, d = act_a[:, 1], act_a[:, 2], act_a[:, 3]
        tr, tc = r + jnp.asarray(D)[d, 0], c + jnp.asarray(D)[d, 1]
        cell = lambda x, i, j: jax.vmap(lambda xi, ii, jj: xi[ii, jj])(x, i, j)
        new = moved & ~cell(own, tr, tc) & ~cell(opp, tr, tc) & ~cell(o.castles, tr, tc)
        back = moved & (prev[:, 0] == tr) & (prev[:, 1] == tc) & (prev[:, 2] == r) & (prev[:, 3] == c)
        guard = jnp.where(own & (dist <= 2), army, 0).sum((1, 2))
        threat = jnp.where(opp & (dist <= 8), army, 0).max((1, 2))
        kl = entropy = 0.0
        if ref is not None:
            la = jax.vmap(lambda g, m, t: _logits(a, g, m, t))(*side_a[1:])
            lr_ = jax.vmap(lambda g, m, t: _logits(ref, g, m, t))(*side_a[1:])
            pa = jax.nn.log_softmax(la)
            kl = (jnp.exp(pa) * (pa - jax.nn.log_softmax(lr_))).sum(-1)
            entropy = -(jnp.exp(pa) * pa).sum(-1)
        land_a, land_b = own.sum((1, 2)), opp.sum((1, 2))  # B's land as A sees it: only the visible part
        land_b = pick(jax.vmap(lambda x: x.owned_cells.sum((1, 2)))(obs), 1 - seat)
        t = states.time
        s = dict(moves=s["moves"] + live * moved, new=s["new"] + live * new, back=s["back"] + live * back,
                 danger=s["danger"] + live * (threat > guard), ticks=s["ticks"] + live, kl=s["kl"] + live * kl,
                 entropy=s["entropy"] + live * entropy,
                 land50=jnp.where(t == 50, land_a, s["land50"]), land100=jnp.where(t == 100, land_a, s["land100"]),
                 opp50=jnp.where(t == 50, land_b, s["opp50"]), opp100=jnp.where(t == 100, land_b, s["opp100"]),
                 end=s["end"])
        states = jax.vmap(lambda st, ac: game.step(st, ac, **CURRENT)[0])(states, actions)
        s["end"] = jnp.where(live.astype(bool) & (states.winner >= 0), t + 1.0, s["end"])
        prev = jnp.where(moved[:, None], jnp.stack([r, c, tr, tc], 1), prev)
        return (states, memory, prev, s), None

    prev = jnp.full((2 * n, 4), -1, jnp.int32)
    (states, _, _, s), _ = jax.lax.scan(tick, (states, memory, prev, stats0), jr.split(key, ticks))
    return states.winner, seat, s


def play(a, b, grids, ticks=1200, ref=None, seed=0):
    """a, b: networks or rule bots; ref: a network to measure KL(a || ref) on a's positions."""
    agent = load(BC)  # only for the observation memory functions, the same for every network
    winner, seat, s = _play(a, b, ref, agent.augment_fn, agent.init_obs_state_fn(PAD, PAD),
                            jnp.asarray(grids), distances(grids), jr.PRNGKey(seed), ticks)
    winner, seat = np.asarray(winner), np.asarray(seat)
    s = {k: np.asarray(v) for k, v in s.items()}
    wins, losses = int((winner == seat).sum()), int(((winner >= 0) & (winner != seat)).sum())
    moves = max(s["moves"].sum(), 1)
    out = dict(games=len(winner), wins=wins, losses=losses, draws=len(winner) - wins - losses,
               score=round((wins + 0.5 * (len(winner) - wins - losses)) / len(winner), 4),
               land50=round(float(s["land50"].mean()), 2), land100=round(float(s["land100"].mean()), 2),
               opp_land50=round(float(s["opp50"].mean()), 2), opp_land100=round(float(s["opp100"].mean()), 2),
               new_land_per_move=round(float(s["new"].sum() / moves), 4),
               straight_back_per_move=round(float(s["back"].sum() / moves), 4),
               danger_share=round(float(s["danger"].sum() / max(s["ticks"].sum(), 1)), 4),
               ticks_median=float(np.median(s["end"])), decided=int((winner >= 0).sum()))
    if ref is not None:
        out["kl_to_ref"] = round(float(s["kl"].sum() / max(s["ticks"].sum(), 1)), 4)
        out["entropy"] = round(float(s["entropy"].sum() / max(s["ticks"].sum(), 1)), 4)
    return out


def opponent(name):
    if name == "expander":
        return ExpanderAgent()
    if name == "hunter":
        return HunterAgent()
    return load(name).network


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("--vs", default=str(BC))
    ap.add_argument("--maps", type=int, default=64)
    ap.add_argument("--ticks", type=int, default=1200)
    a = ap.parse_args()
    grids = val_maps(a.maps)
    net = load(a.a).network
    vs = opponent(a.vs)
    ref = load(BC).network if isinstance(vs, eqx.Module) else None
    print(json.dumps(dict(a=a.a, vs=a.vs, ticks=a.ticks, **play(net, vs, grids, a.ticks, ref))), flush=True)


if __name__ == "__main__":
    main()
