"""PPO self-play from the BC network, with AverageJoe's training loop (settings: README decision log, 2026-12-04).

Training runs in chunks of AverageJoe's `train`. After each chunk the full state is saved (network, optimizer,
iterations) and the network is evaluated on the validation maps against the frozen BC network and Expander; the best
by score against BC is kept (best.eqx among checkpoints with land vs Expander at ticks 50 and 100 >= 95% of BC's,
best_any.eqx among all). It stops before --until, on --iters, or on a collapse: land vs Expander below 85% (tick 50)
or 90% (tick 100) of BC's, or the policy's entropy more than 1 above BC's.

  python -m raobot.ppo --out checkpoints/ppo/ppo1 --until 13:00            # first run
  python -m raobot.ppo --out checkpoints/ppo/ppo1 --until 20:00 --resume   # continue from checkpoints/ppo/ppo1/state.eqx
  python -m raobot.ppo --out checkpoints/ppo/ppo_pilot --pilot             # a few iterations, small evals

Writes in --out: state.eqx + state.json (to resume), ppo_<iters>.eqx and best.eqx (networks, loadable like bc.eqx),
evals.jsonl, and the training log on stdout.
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from raobot.upstream import activate

activate()

import argparse
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import optax

from raobot.settings import ROOT, CONFIG
from raobot import evaluate
from raobot.policy import blocked
from raobot.rules import CURRENT

from config import Config
from generals.agents import ExpanderAgent, HunterAgent
from generals.core.env import GeneralsEnv
from logger import Logger
from networks import NETWORK_REGISTRY, build_network
from networks.transformer import HistoryTransformer
from train.ppo import train


class RaoTransformer(HistoryTransformer):
    """AverageJoe's network with `blocked` actions masked, so sampling and the update both leave them out.
    Same parameters, so its weights load as a HistoryTransformer (play window, online bot) and the other way round."""

    def _forward(self, obs, mask, temporal_data, allow_pass=True):
        logits, value, value_aux = super()._forward(obs, mask, temporal_data, allow_pass)
        return jnp.where(blocked(obs), -1e9, logits), value, value_aux


NETWORK_REGISTRY["raobot_transformer"] = dict(NETWORK_REGISTRY["history_transformer"], cls=RaoTransformer)

SETTINGS = dict(
    network="raobot_transformer",
    # maps like MeltedToast's (5-95%): sides 18-22, mountains 0.18-0.24, 10-11 castles of 40-50, generals 15-28 apart
    min_grid_size=18, max_grid_size=22, mountain_density_min=0.18, mountain_density_max=0.24,
    num_cities_min=10, num_cities_max=11, castle_val_min=40, castle_val_max=51,
    min_generals_distance=15, max_generals_distance=28, curriculum=None, truncation=2048,
    pool_size=10_000, reset_pool_every=20,
    # keep the BC skills: small entropy bonus, small constant learning rate
    ent_coef_start=0.001, ent_coef_end=0.001, ent_coef_min=0.001, ent_schedule="linear",
    lr=2e-5, lr_schedule="linear", lr_decay_iters=0,
    # sized for a 12 GB laptop GPU
    num_envs=128, num_steps=128, minibatch_size=512, num_epochs=1,
    # AverageJoe's own evals and checkpoints are replaced by ours
    eval_every=10 ** 9, eval_games=2, ref_eval_every=0, ckpt_every=10 ** 9, save_every=10 ** 9,
)


CHUNK_OVERHEAD_S = 90


def config(**over):
    cfg = Config.from_yaml(str(CONFIG))
    for k, v in {**SETTINGS, **over}.items():
        object.__setattr__(cfg, k, v)
    return cfg


def make_env(cfg):
    return GeneralsEnv(
        min_grid_size=cfg.min_grid_size, max_grid_size=cfg.max_grid_size, pad_to=cfg.pad_to,
        min_generals_distance=cfg.min_generals_distance, max_generals_distance=cfg.max_generals_distance,
        truncation=cfg.truncation, pool_size=cfg.pool_size, castle_val_range=(cfg.castle_val_min, cfg.castle_val_max),
        num_castles_range=(cfg.num_cities_min, cfg.num_cities_max),
        mountain_density_range=(cfg.mountain_density_min, cfg.mountain_density_max),
        **CURRENT)  # generals.io's rule for two generals captured on the same tick


WARMUP_LR = 1e-4  # the value head alone is one linear layer: at 2e-5 its loss barely moved in the pilot


def optimizer(cfg, value_only=False):
    lr = WARMUP_LR if value_only else cfg.lr
    opt = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm), optax.adam(lr))
    if not value_only:
        return opt
    # warm-up: only the value head learns, so the policy stays exactly BC's while the critic adapts to self-play
    return optax.multi_transform({"value": opt, "frozen": optax.set_to_zero()}, value_labels)


def value_labels(params):
    labels = jax.tree.map(lambda _: "frozen", params)
    return eqx.tree_at(lambda m: m.value_head, labels, replace_fn=lambda vh: jax.tree.map(lambda _: "value", vh))


def run_chunk(network, opt, opt_state, cfg, iters, offset, key):
    cfg = config(**{**{k: getattr(cfg, k) for k in SETTINGS}, "num_iters": iters, "iteration_offset": offset})
    env = make_env(cfg)
    key, pool_key = jr.split(key)
    pool, _ = env.reset(pool_key)
    bundle = NETWORK_REGISTRY[cfg.network]
    network, opt_state = train(env, pool, network, opt, opt_state, Logger(None), key, cfg, bundle,
                               "/nonexistent", "raobot_ppo")  # checkpoints are disabled in SETTINGS
    return network, opt_state


def save(path, tree):
    tmp = path.with_suffix(".tmp")
    eqx.tree_serialise_leaves(tmp, tree)
    os.replace(tmp, path)


def peak_gb():
    stats = jax.devices()[0].memory_stats() or {}
    return round(stats.get("peak_bytes_in_use", 0) / 2 ** 30, 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init", default=str(evaluate.BC))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--until", help="HH:MM today (tomorrow if already past): stop and save before then")
    ap.add_argument("--iters", type=int, default=10 ** 9, help="stop after this many iterations in all")
    ap.add_argument("--chunk-minutes", type=float, default=60)
    ap.add_argument("--warmup-iters", type=int, default=30)
    ap.add_argument("--maps", type=int, default=64)
    ap.add_argument("--ticks", type=int, default=1200)
    ap.add_argument("--pilot", action="store_true", help="warm-up 3 + 2 chunks of 4 iterations, small evals")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.pilot:
        a.warmup_iters, a.iters, a.maps, a.ticks = 3, 11, 4, 200

    jax.config.update("jax_default_matmul_precision", "tensorfloat32")  # as AverageJoe's main
    jax.config.update("jax_compilation_cache_dir", str(ROOT / "checkpoints/cache/jax"))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 2)

    a.out.mkdir(parents=True, exist_ok=True)
    deadline = None
    if a.until:
        h, m = map(int, a.until.split(":"))
        deadline = datetime.now().replace(hour=h, minute=m, second=0, microsecond=0)
        if deadline <= datetime.now():
            deadline += timedelta(days=1)
        print(f"Stops before {deadline:%Y-%m-%d %H:%M}", flush=True)

    cfg = config()
    network = build_network(cfg, jr.PRNGKey(a.seed))
    full = optimizer(cfg)
    meta = dict(iters=0, warmed_up=False, best_score=-1.0)
    if a.resume:
        template = (network, full.init(eqx.filter(network, eqx.is_array)))
        network, opt_state = eqx.tree_deserialise_leaves(a.out / "state.eqx", template)
        meta = json.loads((a.out / "state.json").read_text())
        print(f"Resumed at iteration {meta['iters']}", flush=True)
    else:
        network = eqx.tree_deserialise_leaves(a.init, network)
        opt_state = None
        print(f"Starting from {a.init}", flush=True)

    grids = evaluate.val_maps(a.maps)
    ref = evaluate.load(evaluate.BC).network
    expander, hunter = ExpanderAgent(), HunterAgent()
    key = jr.PRNGKey(a.seed + meta["iters"])

    def evaluate_and_save(tag):
        t = time.time()
        row = dict(iters=meta["iters"], tag=tag, time=f"{datetime.now():%H:%M}",
                   vs_bc=evaluate.play(network, ref, grids, a.ticks, ref=ref),
                   vs_expander=evaluate.play(network, expander, grids, a.ticks),
                   vs_hunter=evaluate.play(network, hunter, grids, a.ticks), peak_gb=peak_gb())
        base = meta.get("base")
        land = row["vs_expander"]
        row["guardrail_ok"] = base is None or (land["land50"] >= 0.95 * base["land50"]
                                               and land["land100"] >= 0.95 * base["land100"])
        row["eval_s"] = round(time.time() - t)
        net_path = a.out / f"ppo_{meta['iters']}.eqx"
        save(net_path, network)
        # best.eqx: the best score vs BC among checkpoints within the land guardrail; best_any.eqx: among all
        if row["guardrail_ok"] and row["vs_bc"]["score"] > meta["best_score"]:
            meta["best_score"] = row["vs_bc"]["score"]
            meta["best"] = net_path.name
            save(a.out / "best.eqx", network)
        if row["vs_bc"]["score"] > meta.get("best_any_score", -1.0):
            meta["best_any_score"], meta["best_any"] = row["vs_bc"]["score"], net_path.name
            save(a.out / "best_any.eqx", network)
        with open(a.out / "evals.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"EVAL {json.dumps(row)}", flush=True)
        return row

    def save_state():
        save(a.out / "state.eqx", (network, opt_state))
        (a.out / "state.json").write_text(json.dumps(meta))

    def left_s():
        return (deadline - datetime.now()).total_seconds() if deadline else float("inf")

    if not meta["warmed_up"]:
        t = time.time()
        key, k = jr.split(key)
        warm = optimizer(cfg, value_only=True)
        network, _ = run_chunk(network, warm, warm.init(eqx.filter(network, eqx.is_array)), cfg,
                               a.warmup_iters, 0, k)
        meta["warmed_up"], meta["warmup_s"] = True, round(time.time() - t)
        opt_state = full.init(eqx.filter(network, eqx.is_array))
        print(f"Value warm-up: {a.warmup_iters} iterations in {meta['warmup_s']} s", flush=True)
        save_state()
        base = evaluate_and_save("after value warm-up (policy = BC)")
        meta["base"] = dict(land50=base["vs_expander"]["land50"], land100=base["vs_expander"]["land100"],
                            entropy=base["vs_bc"]["entropy"])
        save_state()

    s_per_iter, eval_s = None, 300.0
    while meta["iters"] < a.iters:
        chunk_s = a.chunk_minutes * 60 if not a.pilot else 0
        budget = min(chunk_s, left_s() - eval_s - 300) if deadline else chunk_s
        # every chunk compiles again for about a minute (AverageJoe's train builds its jitted functions anew)
        iters = 4 if a.pilot else (max(int((budget - CHUNK_OVERHEAD_S) / s_per_iter), 0) if s_per_iter else 100)
        iters = min(iters, a.iters - meta["iters"])
        if iters < 5 and not a.pilot:
            print("Not enough time left for another chunk", flush=True)
            break
        t = time.time()
        key, k = jr.split(key)
        network, opt_state = run_chunk(network, full, opt_state, cfg, iters, meta["iters"], k)
        s_per_iter = max((time.time() - t - CHUNK_OVERHEAD_S) / iters, 1.0)
        meta["iters"] += iters
        save_state()
        print(f"Chunk: {iters} iterations in {time.time() - t:.0f} s ({s_per_iter:.1f} s each); "
              f"peak GPU {peak_gb()} GB", flush=True)
        row = evaluate_and_save("chunk")
        save_state()  # keep best / best_any in state.json in step with the files
        eval_s = max(eval_s, row["eval_s"] * 1.2)
        land = row["vs_expander"]
        base = meta["base"]
        # the pilot (16 iterations, 64 maps vs Expander): land at tick 50 94% of BC's, at tick 100 112%. PPO changes
        # the opening quickly, so the 95% guardrail only picks best.eqx; training stops on a clear collapse
        if land["land50"] < 0.85 * base["land50"] or land["land100"] < 0.9 * base["land100"]:
            print(f"STOP: land vs Expander collapsed ({land['land50']}/{land['land100']} vs BC's "
                  f"{base['land50']}/{base['land100']})", flush=True)
            break
        if row["vs_bc"]["entropy"] > base["entropy"] + 1.0:  # a 1-round try with AverageJoe's settings: 0.41 -> 3.97
            print(f"STOP: entropy {row['vs_bc']['entropy']} is more than 1 above BC's {base['entropy']}", flush=True)
            break
    save_state()
    print(f"Done at iteration {meta['iters']}; best {meta.get('best')} (score vs BC {meta['best_score']})", flush=True)


if __name__ == "__main__":
    main()
