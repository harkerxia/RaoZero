"""raobot.remote.online on recorded games: what generals.io would send, decoded and padded, must equal the padded
simulator observation the network was trained on; actions must map back to the same move."""
import jax.numpy as jnp
import numpy as np
import pytest

from raobot import ROOT, bc
from raobot.remote.online import Bot, Client, pad
from raobot.policy import choose

from generals.core import game
from generals.core.action import compute_valid_move_mask
from raobot.remote.state import GeneralsIOstate
from networks import obs_to_array
from networks.common import decode_action

TICKS = 150


def server_update(obs, p, t):
    """The game_update generals.io sends player p at tick t, built from p's unpadded observation."""
    h, w = obs.armies.shape
    terrain = np.full((h, w), -1)
    terrain[np.asarray(obs.owned_cells)] = p
    terrain[np.asarray(obs.opponent_cells)] = 1 - p
    terrain[np.asarray(obs.mountains)] = -2
    terrain[np.asarray(obs.fog_cells)] = -3
    terrain[np.asarray(obs.structures_in_fog)] = -4
    m = [w, h, *np.asarray(obs.armies).ravel().tolist(), *terrain.ravel().tolist()]
    cities = np.flatnonzero(np.asarray(obs.castles).ravel()).tolist()
    generals = [-1, -1]
    for i in np.flatnonzero(np.asarray(obs.generals).ravel()):
        generals[p if np.asarray(obs.owned_cells).ravel()[i] else 1 - p] = int(i)
    scores = [dict(i=1 - p, tiles=int(obs.opponent_land_count), total=int(obs.opponent_army_count)),
              dict(i=p, tiles=int(obs.owned_land_count), total=int(obs.owned_army_count))]  # not in index order
    return dict(turn=t + 1, map_diff=[0, len(m), *m], cities_diff=[0, len(cities), *cities], generals=generals,
                scores=scores)


def replays():
    """(padded state, unpadded state, labels) of two validation games of TICKS or more on a map not PAD x PAD."""
    games, _ = bc.load_games(["meltedtoast"], True)
    sizes, off = np.asarray(games["size"]), np.asarray(games["offsets"])
    picked = [g for g in range(len(sizes)) if sizes[g][0] != sizes[g][1] and max(sizes[g]) < bc.PAD
              and off[g + 1] - off[g] >= TICKS][:2]
    assert len(picked) == 2
    for g in picked:
        grid = jnp.asarray(games["grids"][g], jnp.int32)
        h, w = sizes[g]
        yield (game.create_initial_state(grid), game.create_initial_state(grid[:h, :w]),
               np.asarray(games["labels"][off[g]:off[g + 1]]).astype(np.int32))


def step(state, lab):
    return game.step(state, jnp.stack([decode_action(int(x), bc.PAD) for x in lab]), legacy_move_priority=True)[0]


def test_decoded_and_padded_observation_matches_training():
    for full, small, labels in replays():
        states = [GeneralsIOstate(dict(usernames=["a", "b"], playerIndex=p, replay_id="x")) for p in range(2)]
        for t in range(TICKS):
            for p in range(2):
                states[p].update(server_update(game.get_observation(small, p), p, t))
                online, want = pad(states[p].get_observation()), game.get_observation(full, p)
                np.testing.assert_array_equal(obs_to_array(online), obs_to_array(want), err_msg=f"tick {t} player {p}")
                np.testing.assert_array_equal(compute_valid_move_mask(online.armies, online.owned_cells, online.mountains),
                                              compute_valid_move_mask(want.armies, want.owned_cells, want.mountains))
            full, small = step(full, labels[t]), step(small, labels[t])


@pytest.mark.parametrize("d, delta", [(0, (-1, 0)), (1, (1, 0)), (2, (0, -1)), (3, (0, 1))])
@pytest.mark.parametrize("half", [0, 1])
def test_action_reaches_the_server_as_the_same_move(d, delta, half):
    client = Client.__new__(Client)  # no connection
    client.game_state = type("S", (), {"map": [17, 21]})()  # width 17, height 21
    client.agent = type("A", (), {"act": lambda self, obs: np.array([0, 9, 5, d, half])})()
    src, dst, split = client._generate_action(None)
    assert (src // 17, src % 17) == (9, 5)
    assert (dst // 17 - 9, dst % 17 - 5) == delta
    assert split == half
    client.agent = type("A", (), {"act": lambda self, obs: np.array([1, 0, 0, 0, 0])})()
    assert client._generate_action(None) is None


def move_index(a):
    return 8 * bc.GC if a[0] else (a[3] + 4 * a[4]) * bc.GC + a[1] * bc.PAD + a[2]


def test_bot_picks_what_the_play_window_picks():
    """Same move every tick, up to bf16 near-ties: the bot compiles the whole step as one function, so rounding
    can differ from the separately compiled reference and swap two moves whose logits are almost equal."""
    bot = Bot(ROOT / "checkpoints/bc/bc_long3/bc.eqx")
    full, small, labels = next(replays())
    state, memory = GeneralsIOstate(dict(usernames=["a", "b"], playerIndex=0, replay_id="x")), bot.init_memory(bc.PAD, bc.PAD)
    for t in range(TICKS):
        state.update(server_update(game.get_observation(small, 0), 0, t))
        got = bot.act(state.get_observation())
        obs = game.get_observation(full, 0)
        aug, memory = bot.augment(obs_to_array(obs), memory)
        mask = compute_valid_move_mask(obs.armies, obs.owned_cells, obs.mountains)
        temporal = jnp.stack([memory.opponent_army_history, memory.opponent_land_history])
        want = np.asarray(choose(bot.network, aug, mask, temporal))
        if not np.array_equal(got, want):
            assert not got[0] and not want[0], f"tick {t}: {got} vs {want}"  # a pass never comes from a tie
            logits = np.asarray(bot.network._forward(aug, mask, temporal)[0], np.float32)
            gap = abs(logits[move_index(got)] - logits[move_index(want)])
            assert gap < 0.05, f"tick {t}: {got} vs {want}, logits {gap:.3f} apart"
        full, small = step(full, labels[t]), step(small, labels[t])
    assert len(bot.log) == TICKS and bot.log[-1]["raw_timestep"] == TICKS - 1
