"""Convert MeltedToast and HF replays to one .npz per source, replay-checked under the old rules.

Usage: python -m raobot.convert [--source meltedtoast|hf] [--workers 6] [--limit N]

Per game: grid (24x24), winner, split, per-side activity, and one label per (tick, player).
`sides` marks players we may learn from; activity filtering happens at load time (raobot.bc).
A label is AverageJoe's flat action index (encode_action); "no move" is PASS.
Games that do not reproduce exactly are left out and listed in excluded.json.
"""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

from raobot.upstream import activate

activate()

import argparse
import hashlib
import json
import multiprocessing as mp

import numpy as np

from raobot.settings import ROOT, PAD, GC, OPENING

import replay_agreement as ra

ra.PAD = PAD  # upstream default is 23; AverageJoe pads to 24
PASS = 8 * GC
OUT = ROOT / "data/processed"


def load_meltedtoast():
    seen = set()
    for f in sorted((ROOT / "data/raw/meltedtoast").glob("replays_*/*.json")):
        d = json.loads(f.read_text())
        if d["id"] in seen:
            continue
        seen.add(d["id"])
        d["version"] = 0
        d["moves"] = [[m["index"], m["start"], m["end"], m["is50"], m["turn"]] for m in d["moves"]]
        d["stars"] = [0, 0]
        d["winner"] = d["usernames"].index(d["ranking"][0])
        d["sides"] = [n == "MeltedToast" for n in d["usernames"]]
        yield d


def load_hf():
    import pyarrow.parquet as pq

    for d in pq.read_table(ROOT / "external/data/hf/train.parquet").to_pylist():
        d["winner"] = None  # every game in this set ends by a capture
        d["sides"] = [True, True]
        yield d


def convert(row):
    """Returns (record, None) or (None, reason)."""
    p = ra.prepare(row)
    if p["exclude"]:
        return None, p["exclude"]
    meta, acts = p["meta"], p["actions"]
    capture = meta["recorded_end_is_capture"]
    winner = meta["recorded_winner"] if row["winner"] is None else row["winner"]
    if winner < 0:
        return None, "no winner"

    r = ra.analyse(p)
    if r["leg_n_illegal"]:
        return None, f"illegal move: {r['leg_first_illegal_reason']}"
    if capture and not r["leg_ended_exact"]:
        return None, "simulation does not end on the recorded tick"
    if capture and r["leg_sim_winner"] != winner:
        return None, "simulation winner differs"
    if not capture and not r["leg_never_ended"]:
        return None, "surrender game ends early in simulation"

    moved = acts[:, :, 0] == 0
    end = len(acts)
    if not capture:  # surrender: drop the tail after the loser stopped moving
        t = np.nonzero(moved[:, 1 - winner])[0]
        end = int(t[-1]) + 1 if len(t) else 0
    if end <= OPENING:
        return None, "too short"
    active = moved[OPENING:end].mean(axis=0)

    a = acts[:end]
    idx = (a[..., 3] + 4 * a[..., 4]) * GC + a[..., 1] * PAD + a[..., 2]
    labels = np.where(a[..., 0] == 1, PASS, idx).astype(np.int16)
    return dict(id=row["id"], grid=p["grid"].astype(np.int8), labels=labels, winner=winner, active=active,
                sides=row["sides"], names=row["usernames"], stars=row["stars"], capture=capture,
                val=int(hashlib.md5(row["id"].encode()).hexdigest(), 16) % 100 < 2), None


def _init():
    import jax

    jax.config.update("jax_compilation_cache_dir", str(ROOT / "data/processed/.jax_cache"))


def _work(row):
    rec, reason = convert(row)
    return row["id"], rec, reason


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--source", choices=["meltedtoast", "hf"], action="append")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in a.source or ["meltedtoast", "hf"]:
        rows = list({"meltedtoast": load_meltedtoast, "hf": load_hf}[name]())[: a.limit]
        rows.sort(key=lambda r: r["moves"][-1][4] if r["moves"] else 0)  # similar lengths share a compile
        recs, excluded = [], {}
        with mp.get_context("spawn").Pool(a.workers, initializer=_init) as pool:
            for i, (gid, rec, reason) in enumerate(pool.imap_unordered(_work, rows, chunksize=8), 1):
                if rec is None:
                    excluded[gid] = reason
                else:
                    recs.append(rec)
                if i % 1000 == 0:
                    print(name, i, len(recs), flush=True)
        recs.sort(key=lambda r: r["id"])
        np.savez_compressed(
            OUT / f"{name}.npz",
            grids=np.stack([r["grid"] for r in recs]),
            labels=np.concatenate([r["labels"] for r in recs]),
            offsets=np.cumsum([0] + [len(r["labels"]) for r in recs]),
            winner=np.array([r["winner"] for r in recs], np.int8),
            active=np.stack([r["active"] for r in recs]).astype(np.float32),
            sides=np.array([r["sides"] for r in recs]),
            val=np.array([r["val"] for r in recs]),
            capture=np.array([r["capture"] for r in recs]),
            stars=np.array([r["stars"] for r in recs], np.int16),
            ids=np.array([r["id"] for r in recs]),
            names=np.array([r["names"] for r in recs]),
        )
        (OUT / f"{name}_excluded.json").write_text(json.dumps(excluded, indent=1))
        print(f"{name}: {len(rows)} games, kept {len(recs)}, excluded {len(excluded)}", flush=True)


if __name__ == "__main__":
    main()
