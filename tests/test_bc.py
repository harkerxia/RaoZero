"""Needs data/processed (python -m raozero.convert). Run: python -m pytest tests"""
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from raozero import ROOT, bc

import generals
from generals.core import game
from generals.core.action import compute_valid_move_mask
from networks import obs_to_array
from networks.common import augment_obs, decode_action, init_obs_state

SOURCES = ["meltedtoast", "hf"]


def npz(name):
    return np.load(ROOT / f"data/processed/{name}.npz")


def test_uses_legacy_simulator():
    assert "generals-bots-legacy" in generals.__file__


def test_ids_unique_and_split_disjoint():
    ids = np.concatenate([npz(s)["ids"] for s in SOURCES])
    val = np.concatenate([npz(s)["val"] for s in SOURCES])
    assert len(set(ids)) == len(ids)
    assert not set(ids[val]) & set(ids[~val]) and val.any()


def test_meltedtoast_winner_matches_folder_and_only_their_side_is_used():
    z = npz("meltedtoast")
    won = {f.stem for f in (ROOT / "data/raw/meltedtoast/replays_win").glob("*.json")}
    lost = {f.stem for f in (ROOT / "data/raw/meltedtoast/replays_lose").glob("*.json")}
    assert won and lost and not won & lost and set(z["ids"]) <= won | lost
    for i, names, w, use in zip(z["ids"], z["names"], z["winner"], z["sides"]):
        assert (names[w] == "MeltedToast") == (i in won)
        assert all(n == "MeltedToast" for n in names[use])


@pytest.mark.parametrize("source", SOURCES)
def test_labels_are_legal_and_features_match_step_by_step(source):
    """Replays games one at a time with plain upstream calls and compares with the batched loader."""
    z = npz(source)
    rng = np.random.default_rng(0)
    for g in rng.choice(len(z["ids"]), 3, replace=False):
        a, b = z["offsets"][g], z["offsets"][g + 1]
        labels = z["labels"][a:b]
        games = dict(grids=jnp.asarray(z["grids"][g:g + 1]), labels=jnp.asarray(labels),
                     offsets=jnp.array([0, b - a], jnp.int32), winner=jnp.asarray(z["winner"][g:g + 1]),
                     use=jnp.asarray(z["sides"][g:g + 1]))
        carry = bc.start_games(games, jr.PRNGKey(0), 1)
        _, (o, m, tmp, lab, won, use) = bc.rollout(games, carry, jr.PRNGKey(1), int(b - a))
        o, m, tmp, lab = (np.asarray(x.astype(jnp.float32) if x.dtype == jnp.bfloat16 else x).reshape((b - a, 2) + x.shape[1:])
                          for x in (o, m, tmp, lab))
        assert (lab == labels).all()

        # every move label is allowed by the mask
        mv = lab < bc.PAD * bc.PAD * 8
        d, pos = lab // (bc.PAD * bc.PAD), lab % (bc.PAD * bc.PAD)
        t, p = np.nonzero(mv)
        assert m[t, p, pos[mv] // bc.PAD, pos[mv] % bc.PAD, d[mv] % 4].all()

        # compare a stretch of features with a plain single-game loop
        step = jax.jit(lambda s, x: game.step(s, x, legacy_move_priority=True)[0])
        one = jax.jit(lambda s, pl, mem: augment_obs(obs_to_array(game.get_observation(s, pl)), mem), static_argnums=1)
        s = game.create_initial_state(jnp.asarray(z["grids"][g], jnp.int32))
        mems = [init_obs_state(bc.PAD, bc.PAD) for _ in range(2)]
        for k in range(min(120, b - a)):
            for pl in range(2):
                f, mems[pl] = one(s, pl, mems[pl])
                np.testing.assert_array_equal(np.asarray(f.astype(jnp.bfloat16).astype(jnp.float32)), o[k, pl])
                np.testing.assert_array_equal(np.asarray(mems[pl].opponent_army_history), tmp[k, pl, 0])
            s = step(s, jnp.stack([decode_action(jnp.int32(x), bc.PAD) for x in labels[k]]))


def test_game_slot_resets_to_a_fresh_game():
    z = npz("hf")
    g = int(np.argmin(np.diff(z["offsets"])))
    n = int(np.diff(z["offsets"])[g])
    a = z["offsets"][g]
    games = dict(grids=jnp.asarray(z["grids"][g:g + 1]), labels=jnp.asarray(z["labels"][a:a + n]),
                 offsets=jnp.array([0, n], jnp.int32), winner=jnp.asarray(z["winner"][g:g + 1]),
                 use=jnp.asarray(z["sides"][g:g + 1]))
    _, (o, *_) = bc.rollout(games, bc.start_games(games, jr.PRNGKey(0), 1), jr.PRNGKey(1), 2 * n)
    o = o.reshape((2, n, 2) + o.shape[1:]).astype(jnp.float32)
    np.testing.assert_array_equal(np.asarray(o[0]), np.asarray(o[1]))
