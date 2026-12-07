"""Behaviour cloning on AverageJoe's network.

Games are replayed in parallel under the old rules and features are computed on the fly with
AverageJoe's own code, so BC sees exactly the inputs RL will see. Training games get a random
rotation/reflection. Writes next to --out:
  bc.eqx        network with the best validation move loss; AverageJoe's `init_checkpoint` loads it
  bc.state.eqx  full training state, for --resume
  bc.jsonl      log

Usage: python -m raobot.bc --out checkpoints/bc/bc_new/bc.eqx [--init x.eqx] [--resume]
"""
from raobot.upstream import activate

activate()

import argparse
import hashlib
import json
import os
import time
from functools import partial
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax

from raobot.settings import ROOT, PAD, GC, CONFIG
from raobot.rules import REPLAY

from config import Config
from generals.core import game
from generals.core.action import compute_valid_move_mask
from networks import build_network, get_network_bundle, obs_to_array
from networks.common import decode_action
from train.ppo import make_value_loss_fn

MIN_ACTIVE = 0.8      # share of ticks (after the opening, see convert.py) the learned side must move in
MIN_OPP_ACTIVE = 0.5  # same for its opponent; drops games against players who walked away
VAL_PERCENT = 5
WARMUP = 640          # ticks replayed and thrown away first, so parallel games are at different stages
PHASES = (("open", 0, 50), ("mid", 50, 200), ("late", 200, 10**6))  # validation report, in ticks
BUNDLE = get_network_bundle("history_transformer")


def load_games(names, val, root=ROOT / "data/processed"):
    """Concatenate processed sources; keep train or val games with a side to learn from."""
    grids, labels, offsets, winner, use, ids = [], [], [0], [], [], []
    for name in names:
        z = np.load(root / f"{name}.npz")
        lab, off, active = z["labels"], z["offsets"], z["active"]
        side = z["sides"] & (active >= MIN_ACTIVE) & (active[:, ::-1] >= MIN_OPP_ACTIVE)
        in_val = np.array([int(hashlib.md5(i.encode()).hexdigest(), 16) % 100 < VAL_PERCENT for i in z["ids"].tolist()])
        sel = (in_val == val) & side.any(1)
        for g in np.nonzero(sel)[0]:
            labels.append(lab[off[g]:off[g + 1]])
            offsets.append(offsets[-1] + len(labels[-1]))
        grids.append(z["grids"][sel]); winner.append(z["winner"][sel]); use.append(side[sel]); ids.append(z["ids"][sel])
    return make_games(np.concatenate(grids), np.concatenate(labels), offsets, np.concatenate(winner),
                      np.concatenate(use)), np.concatenate(ids)


def make_games(grids, labels, offsets, winner, use):
    open_ = grids != -2  # board size: everything past the last non-mountain row/column plays like padding
    size = np.stack([PAD - open_.any(2)[:, ::-1].argmax(1), PAD - open_.any(1)[:, ::-1].argmax(1)], 1)
    return dict(grids=jnp.asarray(grids), labels=jnp.asarray(labels), offsets=jnp.asarray(np.array(offsets), jnp.int32),
                winner=jnp.asarray(winner), use=jnp.asarray(use), size=jnp.asarray(size, jnp.int32))


def flip_cell(i, size, flip):
    """Mirror an index inside [0, size); indices in the padding stay in the padding."""
    return jnp.where(flip, (size - 1 - i) % PAD, i)


def transform_grid(grid, size, sym):
    """One of 8 symmetries (bit 0: flip rows, bit 1: flip columns, bit 2: then transpose), kept top-left."""
    idx = jnp.arange(PAD)
    grid = grid[flip_cell(idx, size[0], sym & 1)][:, flip_cell(idx, size[1], sym >> 1 & 1)]
    return jnp.where(sym >> 2, grid.T, grid)


def transform_label(lab, size, sym):
    d, r, c = lab // GC, lab % GC // PAD, lab % PAD
    half, d4 = d // 4, d % 4  # 0 up, 1 down, 2 left, 3 right
    flip = jnp.where(d4 < 2, sym & 1, sym >> 1 & 1)
    d4 = d4 ^ flip
    r, c = flip_cell(r, size[0], sym & 1), flip_cell(c, size[1], sym >> 1 & 1)
    t = sym >> 2
    r, c, d4 = jnp.where(t, c, r), jnp.where(t, r, c), jnp.where(t, (d4 + 2) % 4, d4)
    return jnp.where(lab >= 8 * GC, lab, (d4 + 4 * half) * GC + r * PAD + c)


def begin(games, g, sym):
    """Carry for games `g` at tick 0: (game, symmetry, tick, simulator state, per-player observation memory)."""
    n = g.shape[0]
    grids = jax.vmap(transform_grid)(games["grids"][g].astype(jnp.int32), games["size"][g], sym)
    mem = jax.tree.map(lambda x: jnp.broadcast_to(x, (n, 2) + x.shape), BUNDLE["init_obs_state"](PAD, PAD))
    return g, sym, jnp.zeros(n, jnp.int32), jax.vmap(game.create_initial_state)(grids), mem


def start_games(games, key, n):
    """n random games, each under a random symmetry."""
    kg, ks = jr.split(key)
    return begin(games, jr.randint(kg, (n,), 0, games["grids"].shape[0]), jr.randint(ks, (n,), 0, 8))


def observe(state, player, mem):
    obs = game.get_observation(state, player)
    mask = compute_valid_move_mask(obs.armies, obs.owned_cells, obs.mountains)
    aug, mem = BUNDLE["augment_obs"](obs_to_array(obs), mem)
    temporal = jnp.stack([mem.opponent_army_history, mem.opponent_land_history])
    return aug.astype(jnp.bfloat16), mask, temporal, mem


@partial(jax.jit, static_argnames="steps")
def rollout(games, carry, key, steps):
    """Replay `steps` ticks of every parallel game. Samples come back flattened over tick, game, player."""

    def one(g, sym, t, state, mem):
        o, m, tmp, mem = jax.vmap(observe, (None, 0, 0))(state, jnp.arange(2), mem)
        lab = transform_label(games["labels"][games["offsets"][g] + t].astype(jnp.int32), games["size"][g], sym)
        won = jnp.where(jnp.arange(2) == games["winner"][g], 1.0, -1.0)
        state, _ = game.step(state, jax.vmap(decode_action, (0, None))(lab, PAD), **REPLAY)
        t = t + 1
        done = t >= games["offsets"][g + 1] - games["offsets"][g]
        return (t, state, mem, done), (o, m, tmp, lab, won, games["use"][g])

    def tick(carry, key):
        g, sym, t, states, mem = carry
        (t, states, mem, done), data = jax.vmap(one)(g, sym, t, states, mem)
        fresh = start_games(games, key, g.shape[0])
        pick = lambda a, b: jnp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), a, b)
        return jax.tree.map(pick, fresh, (g, sym, t, states, mem)), data

    carry, data = jax.lax.scan(tick, carry, jr.split(key, steps))
    return carry, jax.tree.map(lambda x: x.reshape((-1,) + x.shape[3:]), data)


def per_sample(net, batch, value_loss):
    o, m, tmp, lab, won, _ = batch
    logits, value, aux = jax.vmap(net._forward)(o, m, tmp)
    return dict(ce=-policy_logprob(logits, lab), vloss=jax.vmap(value_loss)(aux, won),
                acc=logits.argmax(-1) == lab, vacc=(value > 0) == (won > 0))


def loss_fn(net, batch, value_loss, vf_coef):
    """Moves are imitated only for usable sides. The value head learns from both players, because
    MeltedToast wins ~90% of their games and a one-sided critic would always predict a win."""
    use = batch[5] / jnp.maximum(batch[5].sum(), 1)
    x = per_sample(net, batch, value_loss)
    stats = dict(ce=(x["ce"] * use).sum(), vloss=x["vloss"].mean(), acc=(x["acc"] * use).sum(), vacc=x["vacc"].mean())
    return stats["ce"] + vf_coef * stats["vloss"], stats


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
        return per_sample(net, jax.tree.map(lambda x: x[idx], data), vl)

    return train_step, eval_step


def batches(data, batch_size, rng):
    idx = rng.permutation(len(data[5]))
    for i in range(0, len(idx) - batch_size + 1, batch_size):
        yield jnp.asarray(idx[i:i + batch_size])


def evaluate(net, eval_step, games, batch_size, n_par=64, chunk=32):
    """Replay every game once from start to end, unrotated. Moves: learned side only. Value: both players."""
    length = np.diff(np.asarray(games["offsets"]))
    order, tot = np.argsort(length), {}

    def add(name, values, weight):
        s, w = tot.get(name, (0.0, 0.0))
        tot[name] = (s + float((values * weight).sum()), w + float(weight.sum()))

    for k in range(0, len(order), n_par):
        g = np.resize(order[k:k + n_par], n_par)  # a short last group is filled up, the filler is not counted
        real = np.arange(n_par) < len(order) - k
        carry = begin(games, jnp.asarray(g), jnp.zeros(n_par, jnp.int32))
        for t0 in range(0, int(length[g].max()), chunk):
            carry, data = rollout(games, carry, jr.PRNGKey(0), chunk)
            t = np.broadcast_to(np.arange(t0, t0 + chunk)[:, None, None], (chunk, n_par, 2))
            ok = ((t < length[g][None, :, None]) & real[None, :, None]).reshape(-1)
            t, idx = t.reshape(-1), np.nonzero(ok)[0]
            for b in range(0, len(idx), batch_size):
                i = np.resize(idx[b:b + batch_size], batch_size)
                w = (np.arange(batch_size) < len(idx) - b).astype(np.float64)
                x = {n: np.asarray(v) for n, v in eval_step(net, data, jnp.asarray(i)).items()}
                use = w * np.asarray(data[5][i])
                for n in ("vloss", "vacc"):
                    add(n, x[n], w)
                for n in ("ce", "acc"):
                    add(n, x[n], use)
                for ph, lo, hi in PHASES:
                    add(f"acc_{ph}", x["acc"], use * ((t[i] >= lo) & (t[i] < hi)))
    return {n: round(s / max(w, 1), 4) for n, (s, w) in tot.items()} | {"moves": int(tot["acc"][1])}


def save(path, tree):
    tmp = path.with_suffix(".tmp")
    eqx.tree_serialise_leaves(tmp, tree)
    os.replace(tmp, path)


def train(net, games, cfg, steps, lr, envs, chunk, batch_size, seed=0, val_games=None, log_every=100, val_every=None,
          out=None, resume=False):
    """Run `steps` gradient steps (rounded up to whole rollouts); returns the network and the logged history."""
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr))
    train_step, eval_step = make_steps(opt, cfg)
    per_chunk = envs * chunk * 2 // batch_size
    carry = start_games(games, jr.PRNGKey(seed), envs)
    # state: network, optimiser, parallel games, rollouts done, best validation loss
    state = (net, opt.init(eqx.filter(net, eqx.is_array)), carry, jnp.int32(0), jnp.float32(jnp.inf))
    state_path = out and out.with_suffix(".state.eqx")
    if resume:
        state = eqx.tree_deserialise_leaves(state_path, state)
    net, opt_state, carry, done, best = state
    done, best, recent, history, t0, first = int(done), float(best), [], [], time.time(), int(done)
    if done == 0:
        for i in range(0, WARMUP, chunk):
            carry, _ = rollout(games, carry, jr.fold_in(jr.PRNGKey(seed + 1), i), chunk)

    while done * per_chunk < steps:
        carry, data = rollout(games, carry, jr.fold_in(jr.PRNGKey(seed), done), chunk)
        for idx in batches(data, batch_size, np.random.default_rng([seed, done])):
            net, opt_state, stats = train_step(net, opt_state, data, idx)
            recent.append(stats)
        del data
        done += 1
        step, last = done * per_chunk, done * per_chunk >= steps
        due = lambda every: every and (last or step // every > (step - per_chunk) // every)
        if due(log_every):
            row = {k: round(float(np.mean([s[k] for s in recent])), 4) for k in recent[0]}
            row.update(step=step, samples_per_s=int((done - first) * per_chunk * batch_size / (time.time() - t0)))
            recent = []
            if val_games is not None and due(val_every):
                row["val"] = evaluate(net, eval_step, val_games, batch_size)
                if out and row["val"]["ce"] < best:
                    best = row["val"]["ce"]
                    save(out, net)
                if out:
                    save(state_path, (net, opt_state, carry, jnp.int32(done), jnp.float32(best)))
            if out:
                with open(out.with_suffix(".jsonl"), "a") as f:
                    f.write(json.dumps(row) + "\n")
            history.append(row)
            print(row, flush=True)
    return net, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", default=["meltedtoast"])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--init")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--vf-coef", type=float, default=0.5, help="weight of the value loss")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=2000, help="a multiple of --log-every")
    a = ap.parse_args()
    if a.out.with_suffix(".state.eqx").exists() and not a.resume:
        ap.error(f"{a.out} already has a training state; pass --resume or choose another --out")
    jax.config.update("jax_default_matmul_precision", "tensorfloat32")
    cfg = Config.from_yaml(str(CONFIG))
    cfg.vf_coef = a.vf_coef
    net = build_network(cfg, jr.PRNGKey(0))
    if a.init:
        net = eqx.tree_deserialise_leaves(a.init, net)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    games, _ = load_games(a.data, False)
    val_games, _ = load_games(a.data, True)
    print(f"games: train {len(games['winner'])}, val {len(val_games['winner'])}", flush=True)
    train(net, games, cfg, a.steps, a.lr, a.envs, a.chunk, a.batch, val_games=val_games, log_every=a.log_every,
          val_every=a.val_every, out=a.out, resume=a.resume)


if __name__ == "__main__":
    main()
