"""Needs data/processed (python -m raobot.convert). Run: python -m pytest tests"""
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from raobot import ROOT, bc
from raobot.settings import ENGINE

import generals
from generals.core import game
from generals.core.action import compute_valid_move_mask
from config import Config
from networks import build_network, obs_to_array
from networks.common import augment_obs, decode_action, init_obs_state

SOURCES = ["meltedtoast", "hf"]


def npz(name):
    return np.load(ROOT / f"data/processed/{name}.npz")


def test_uses_pinned_simulator():
    assert Path(generals.__file__).resolve().parent == ENGINE / "generals"


def test_ids_unique_and_split_disjoint():
    (train, ids), (val, val_ids) = bc.load_games(["meltedtoast"], False), bc.load_games(["meltedtoast"], True)
    assert len(set(ids)) == len(ids) and not set(ids) & set(val_ids)
    assert len(ids) + len(val_ids) == 6436
    assert 0.04 < len(val_ids) / 6436 < 0.06
    # games MeltedToast resigned because the opponent never moved
    resigned = {"r9omoaM28", "rFtDV_Y5U", "HtCR65gWO", "rdzhUFW15", "r57qEpRlu", "BF9ykijHd", "B57_A8N8u"}
    assert not resigned & (set(ids) | set(val_ids)) and resigned <= set(npz("meltedtoast")["ids"])
    # the concatenated games are the same games
    z = npz("meltedtoast")
    where = {i: k for k, i in enumerate(z["ids"])}
    for games, names in ((train, ids), (val, val_ids)):
        for k in (0, len(names) // 2, len(names) - 1):
            g = where[names[k]]
            a, b = z["offsets"][g:g + 2]
            c, d = np.asarray(games["offsets"])[k:k + 2]
            assert (np.asarray(games["labels"][c:d]) == z["labels"][a:b]).all()
            assert (np.asarray(games["grids"][k]) == z["grids"][g]).all()
            assert int(games["winner"][k]) == z["winner"][g]


def test_meltedtoast_winner_matches_folder_and_only_their_side_is_used():
    z = npz("meltedtoast")
    won = {f.stem for f in (ROOT / "data/raw/meltedtoast/replays_win").glob("*.json")}
    lost = {f.stem for f in (ROOT / "data/raw/meltedtoast/replays_lose").glob("*.json")}
    assert won and lost and not won & lost and set(z["ids"]) <= won | lost
    for i, names, w, use in zip(z["ids"], z["names"], z["winner"], z["sides"]):
        assert (names[w] == "MeltedToast") == (i in won)
        assert all(n == "MeltedToast" for n in names[use])


def one_game(z, g):
    """A one-game dataset and its length."""
    a, b = z["offsets"][g:g + 2]
    return bc.make_games(z["grids"][g:g + 1], z["labels"][a:b], [0, b - a], z["winner"][g:g + 1], z["sides"][g:g + 1]), int(b - a)


def replay(games, n, sym=0, ticks=None):
    """Batched loader output for one game under one symmetry, shaped (tick, player, ...)."""
    ticks = ticks or n
    carry, out = bc.rollout(games, bc.begin(games, jnp.zeros(1, jnp.int32), jnp.full(1, sym, jnp.int32)), jr.PRNGKey(1), ticks)
    return [np.asarray(x.astype(jnp.float32) if x.dtype == jnp.bfloat16 else x).reshape((ticks, 2) + x.shape[1:]) for x in out]


@pytest.mark.parametrize("source", SOURCES)
def test_labels_are_legal_and_features_match_step_by_step(source):
    """Replays games one at a time with plain upstream calls and compares whole games with the batched loader."""
    z = npz(source)
    rng = np.random.default_rng(0)
    for g in rng.choice(len(z["ids"]), 3, replace=False):
        games, n = one_game(z, g)
        labels = z["labels"][z["offsets"][g]:z["offsets"][g + 1]]
        o, m, tmp, lab, won, use = replay(games, n)
        assert (lab == labels).all()

        # every move label is allowed by the mask
        mv = lab < bc.GC * 8
        d, pos = lab // bc.GC, lab % bc.GC
        t, p = np.nonzero(mv)
        assert m[t, p, pos[mv] // bc.PAD, pos[mv] % bc.PAD, d[mv] % 4].all()

        step = jax.jit(lambda s, x: game.step(s, x, legacy_move_priority=True)[0])
        one = jax.jit(lambda s, pl, mem: augment_obs(obs_to_array(game.get_observation(s, pl)), mem), static_argnums=1)
        s = game.create_initial_state(jnp.asarray(z["grids"][g], jnp.int32))
        mems = [init_obs_state(bc.PAD, bc.PAD) for _ in range(2)]
        for k in range(n):
            for pl in range(2):
                f, mems[pl] = one(s, pl, mems[pl])
                np.testing.assert_array_equal(np.asarray(f.astype(jnp.bfloat16).astype(jnp.float32)), o[k, pl])
                np.testing.assert_array_equal(np.asarray(mems[pl].opponent_army_history), tmp[k, pl, 0])
                np.testing.assert_array_equal(np.asarray(mems[pl].opponent_land_history), tmp[k, pl, 1])
            s = step(s, jnp.stack([decode_action(jnp.int32(x), bc.PAD) for x in labels[k]]))


def np_symmetry(x, sym):
    """The same symmetry written independently with numpy, on the last two axes."""
    x = x[..., ::-1, :] if sym & 1 else x
    x = x[..., ::-1] if sym & 2 else x
    return np.swapaxes(x, -1, -2) if sym & 4 else x


def test_symmetries_replay_to_the_transformed_game():
    z = npz("meltedtoast")
    games_z = np.nonzero(z["capture"] & (np.diff(z["offsets"]) < 300))[0]
    for g in np.random.default_rng(1).choice(games_z, 3, replace=False):
        games, n = one_game(z, g)
        h, w = np.asarray(games["size"][0])
        o, m, tmp, lab, won, use = replay(games, n)
        for sym in range(8):
            hh, ww = (w, h) if sym & 4 else (h, w)
            grid = np.asarray(bc.transform_grid(games["grids"][0], games["size"][0], jnp.int32(sym)))
            assert (grid[:hh, :ww] == np_symmetry(z["grids"][g][:h, :w], sym)).all()
            assert (grid[hh:] == -2).all() and (grid[:, ww:] == -2).all()

            o2, m2, tmp2, lab2, won2, use2 = replay(games, n, sym)
            # everything both players saw, fog included, is the mirrored original;
            # channels 22 and 23 are the cell coordinates, which stay put
            coords = [22, 23]
            np.testing.assert_array_equal(o2[:, :, coords], o[:, :, coords])
            view, view2 = np.delete(o, coords, axis=2), np.delete(o2, coords, axis=2)
            np.testing.assert_array_equal(view2[..., :hh, :ww], np_symmetry(view[..., :h, :w], sym))
            np.testing.assert_array_equal(tmp2, tmp)
            assert (won2 == won).all() and (use2 == use).all()
            # moves stay legal, and PASS stays PASS
            assert ((lab2 == bc.GC * 8) == (lab == bc.GC * 8)).all()
            t, p = np.nonzero(lab2 < bc.GC * 8)
            x = lab2[t, p]
            assert m2[t, p, x % bc.GC // bc.PAD, x % bc.PAD, x // bc.GC % 4].all()
            # the mirrored game also ends by the same capture on the same tick
            state, won_by = game.create_initial_state(jnp.asarray(grid, jnp.int32)), []
            step = jax.jit(lambda s, x: game.step(s, x, legacy_move_priority=True)[0])
            for k in range(n):
                state = step(state, jax.vmap(decode_action, (0, None))(jnp.asarray(lab2[k], jnp.int32), bc.PAD))
                won_by.append(int(state.winner))
            assert won_by[-1] == z["winner"][g] and set(won_by[:-1]) <= {-1}


def test_game_slot_resets_to_a_fresh_game():
    z = npz("hf")
    games, n = one_game(z, int(np.argmin(np.diff(z["offsets"]))))
    carry = bc.begin(games, jnp.zeros(1, jnp.int32), jnp.zeros(1, jnp.int32))
    carry, _ = bc.rollout(games, carry, jr.PRNGKey(1), n)  # now in a new game under a random symmetry
    _, (o, *_) = bc.rollout(games, carry, jr.PRNGKey(2), n)
    sym = int(carry[1][0])
    expected = replay(games, n, sym)[0]
    np.testing.assert_array_equal(np.asarray(o.astype(jnp.float32)).reshape(expected.shape), expected)


SMALL = dict(depth=1, embed_dim=32, n_head=4, conv_dim=16)


def small_net(seed=0):
    cfg = Config.from_yaml(str(bc.CONFIG))
    for k, v in SMALL.items():
        object.__setattr__(cfg, k, v)
    return cfg, build_network(cfg, jr.PRNGKey(seed))


def tiny_games(n=6):
    z = npz("meltedtoast")
    g = np.nonzero(np.diff(z["offsets"]) < 120)[0][:n]
    lab = [z["labels"][z["offsets"][k]:z["offsets"][k + 1]] for k in g]
    return bc.make_games(z["grids"][g], np.concatenate(lab), np.cumsum([0] + [len(x) for x in lab]), z["winner"][g], z["sides"][g])


def test_validation_counts_every_learned_move_once():
    cfg, net = small_net()
    games = tiny_games()
    _, eval_step = bc.make_steps(None, cfg)
    a = bc.evaluate(net, eval_step, games, 64, n_par=4, chunk=16)
    b = bc.evaluate(net, eval_step, games, 50, n_par=3, chunk=32)
    assert a["moves"] == b["moves"] == int(games["offsets"][-1])  # one learned side per game
    assert a == pytest.approx(b, abs=2e-4)


def test_resume_continues_exactly(tmp_path, monkeypatch):
    monkeypatch.setattr(bc, "WARMUP", 72)  # games of 81-100 ticks end, and restart, after the interruption
    cfg, net = small_net()
    kw = dict(lr=1e-3, envs=4, chunk=8, batch_size=16, log_every=4, val_every=4)
    games = tiny_games()
    full, _ = bc.train(net, games, cfg, steps=16, **kw)
    out = tmp_path / "x.eqx"
    bc.train(net, games, cfg, steps=8, val_games=games, out=out, **kw)
    resumed, hist = bc.train(small_net(1)[1], games, cfg, steps=16, val_games=games, out=out, resume=True, **kw)
    assert hist[0]["step"] == 12
    for x, y in zip(jax.tree.leaves(eqx.filter(full, eqx.is_array)), jax.tree.leaves(eqx.filter(resumed, eqx.is_array))):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    # the kept file is a network-only checkpoint
    eqx.tree_deserialise_leaves(out, small_net(2)[1])
