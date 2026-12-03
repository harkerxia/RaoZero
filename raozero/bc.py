"""Behaviour cloning on AverageJoe's network.

Games are replayed in parallel under the old rules and features are computed on the fly with
AverageJoe's own code, so BC sees exactly the inputs RL will see. Saves a network-only .eqx
that AverageJoe's `init_checkpoint` loads.

Usage: python -m raozero.bc --data hf meltedtoast --out checkpoints/bc.eqx [--init x.eqx]
"""
import argparse
import time
from functools import partial
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax

from raozero import ROOT

from config import Config
from generals.core import game
from generals.core.action import compute_valid_move_mask
from networks import build_network, get_network_bundle, obs_to_array
from networks.common import decode_action
from train.ppo import make_value_loss_fn

PAD = 24
MIN_ACTIVE = 0.8  # share of ticks (after the opening) a side must move in
CONFIG = ROOT / "third_party/AverageJoe/configs/custom/L_7d_gae90.yaml"
BUNDLE = get_network_bundle("history_transformer")


def load_games(names, val, root=ROOT / "data/processed"):
    """Concatenate processed sources; keep train or val games with a side to learn from."""
    grids, labels, offsets, winner, use = [], [], [0], [], []
    for name in names:
        z = np.load(root / f"{name}.npz")
        lab, off = z["labels"], z["offsets"]
        side = z["sides"] & (z["active"] >= MIN_ACTIVE)
        sel = (z["val"] == val) & side.any(1)
        for g in np.nonzero(sel)[0]:
            labels.append(lab[off[g]:off[g + 1]])
            offsets.append(offsets[-1] + len(labels[-1]))
        grids.append(z["grids"][sel]); winner.append(z["winner"][sel]); use.append(side[sel])
    return dict(grids=jnp.asarray(np.concatenate(grids)), labels=jnp.asarray(np.concatenate(labels)),
                offsets=jnp.asarray(np.array(offsets), jnp.int32), winner=jnp.asarray(np.concatenate(winner)),
                use=jnp.asarray(np.concatenate(use)))


def start_games(games, key, n):
    """n parallel games: (game index, tick, simulator state, per-player observation memory)."""
    g = jr.randint(key, (n,), 0, games["grids"].shape[0])
    states = jax.vmap(game.create_initial_state)(games["grids"][g].astype(jnp.int32))
    mem = jax.tree.map(lambda x: jnp.broadcast_to(x, (n, 2) + x.shape),
                       BUNDLE["init_obs_state"](PAD, PAD))
    return g, jnp.zeros(n, jnp.int32), states, mem


def observe(state, player, mem):
    obs = game.get_observation(state, player)
    mask = compute_valid_move_mask(obs.armies, obs.owned_cells, obs.mountains)
    aug, mem = BUNDLE["augment_obs"](obs_to_array(obs), mem)
    temporal = jnp.stack([mem.opponent_army_history, mem.opponent_land_history])
    return aug.astype(jnp.bfloat16), mask, temporal, mem


@partial(jax.jit, static_argnames="steps")
def rollout(games, carry, key, steps):
    """Replay `steps` ticks of every parallel game. Samples come back flattened over tick, game, player."""

    def one(g, t, state, mem):
        o, m, tmp, mem = jax.vmap(observe, (None, 0, 0))(state, jnp.arange(2), mem)
        lab = games["labels"][games["offsets"][g] + t].astype(jnp.int32)
        won = jnp.where(jnp.arange(2) == games["winner"][g], 1.0, -1.0)
        state, _ = game.step(state, jax.vmap(decode_action, (0, None))(lab, PAD), legacy_move_priority=True)
        t = t + 1
        done = t >= games["offsets"][g + 1] - games["offsets"][g]
        return (t, state, mem, done), (o, m, tmp, lab, won, games["use"][g])

    def tick(carry, key):
        g, t, states, mem = carry
        (t, states, mem, done), data = jax.vmap(one)(g, t, states, mem)
        fresh = start_games(games, key, g.shape[0])
        pick = lambda a, b: jnp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b)
        return jax.tree.map(pick, fresh, (g, t, states, mem)), data

    carry, data = jax.lax.scan(tick, carry, jr.split(key, steps))
    return carry, jax.tree.map(lambda x: x.reshape((-1,) + x.shape[3:]), data)


def loss_fn(net, batch, value_loss, vf_coef):
    """Moves are imitated only for usable sides. The value head learns from both players, because
    MeltedToast wins ~90% of their games and a one-sided critic would always predict a win."""
    o, m, tmp, lab, won, use = batch
    logits, value, aux = jax.vmap(net._forward)(o, m, tmp)
    use = use / jnp.maximum(use.sum(), 1)
    ce = -(policy_logprob(logits, lab) * use).sum()
    vl = jax.vmap(value_loss)(aux, won).mean()
    stats = dict(ce=ce, vloss=vl, acc=((logits.argmax(-1) == lab) * use).sum(),
                 vacc=((value > 0) == (won > 0)).mean())
    return ce + vf_coef * vl, stats


def policy_logprob(logits, lab):
    """Log-probability of the label. PASS has one slot per cell; we always use cell 0. Summing over the
    slots instead spreads the probability, and AverageJoe's greedy argmax then rarely passes."""
    return jnp.take_along_axis(jax.nn.log_softmax(logits), lab[:, None], 1)[:, 0]


def make_steps(opt, cfg):
    vl = make_value_loss_fn(cfg)

    @eqx.filter_jit
    def train_step(net, opt_state, data, idx):
        batch = jax.tree.map(lambda x: x[idx], data)
        (_, stats), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(net, batch, vl, cfg.vf_coef)
        updates, opt_state = opt.update(grads, opt_state)
        return eqx.apply_updates(net, updates), opt_state, stats

    @eqx.filter_jit
    def eval_step(net, data, idx):
        return loss_fn(net, jax.tree.map(lambda x: x[idx], data), vl, cfg.vf_coef)[1]

    return train_step, eval_step


def batches(data, batch_size, rng):
    idx = rng.permutation(len(data[5]))
    for i in range(0, len(idx) - batch_size + 1, batch_size):
        yield jnp.asarray(idx[i:i + batch_size])


def evaluate(net, eval_step, games, n_games, steps, batch_size, seed=0):
    key, k = jr.split(jr.PRNGKey(seed))
    carry, out = start_games(games, k, n_games), []
    for _ in range(steps):
        key, k = jr.split(key)
        carry, data = rollout(games, carry, k, 32)
        out += [eval_step(net, data, i) for i in batches(data, batch_size, np.random.default_rng(0))]
    return {k: float(np.mean([s[k] for s in out])) for k in out[0]}


def train(net, games, cfg, steps, lr, envs, chunk, batch_size, seed=0, val_games=None, log_every=100, save=None):
    """Run `steps` gradient steps; returns the network and the logged history."""
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr))
    opt_state = opt.init(eqx.filter(net, eqx.is_array))
    train_step, eval_step = make_steps(opt, cfg)
    key, k = jr.split(jr.PRNGKey(seed))
    rng, carry, step, recent, t0, history = np.random.default_rng(seed), start_games(games, k, envs), 0, [], time.time(), []
    while step < steps:
        key, k = jr.split(key)
        carry, data = rollout(games, carry, k, chunk)
        for idx in batches(data, batch_size, rng):
            net, opt_state, stats = train_step(net, opt_state, data, idx)
            step += 1
            recent.append(stats)
            if step % log_every == 0 or step == steps:
                row = {k: round(float(np.mean([s[k] for s in recent])), 4) for k in stats}
                row.update(step=step, samples_per_s=int(step * batch_size / (time.time() - t0)))
                if val_games is not None:
                    row["val"] = evaluate(net, eval_step, val_games, envs, 8, batch_size)
                history.append(row); recent = []
                print(row, flush=True)
                if save:
                    eqx.tree_serialise_leaves(save, net)
            if step >= steps:
                break
    return net, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["hf", "meltedtoast"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--init")
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--log-every", type=int, default=500)
    a = ap.parse_args()
    jax.config.update("jax_default_matmul_precision", "tensorfloat32")
    cfg = Config.from_yaml(str(CONFIG))
    net = build_network(cfg, jr.PRNGKey(0))
    if a.init:
        net = eqx.tree_deserialise_leaves(a.init, net)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    train(net, load_games(a.data, False), cfg, a.steps, a.lr, a.envs, a.chunk, a.batch,
          val_games=load_games(a.data, True), log_every=a.log_every, save=a.out)


if __name__ == "__main__":
    main()
