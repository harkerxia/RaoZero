"""raobot.ppo: training masks exactly the actions play blocks, its weights stay interchangeable with AverageJoe's
network, and the value warm-up moves only the value head."""
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

from raobot import ROOT, bc
from raobot.policy import blocked, select
from raobot.ppo import RaoTransformer, config, optimizer

from evals.agent import Agent
from generals.core import game
from generals.core.action import compute_valid_move_mask
from networks import build_network, obs_to_array
from networks.common import decode_action
from networks.transformer import HistoryTransformer

BC = ROOT / "checkpoints/bc/bc_long3/bc.eqx"


def positions(ticks=range(0, 300, 10)):
    """(augmented observation, mask, temporal) of player 0 in a validation game, every 10 ticks, plus a hand-made
    one with a hopeless castle hit, a hopeless hit on a small enemy cell and a possible one."""
    agent = Agent.load(str(BC), str(bc.CONFIG))
    games, _ = bc.load_games(["meltedtoast"], True)
    off = np.asarray(games["offsets"])
    g = next(i for i in range(len(off) - 1) if off[i + 1] - off[i] > max(ticks))
    state = game.create_initial_state(jnp.asarray(games["grids"][g], jnp.int32))
    labels = np.asarray(games["labels"][off[g]:off[g + 1]]).astype(np.int32)
    memory, out = agent.init_obs_state_fn(bc.PAD, bc.PAD), []
    for t in range(max(ticks) + 1):
        obs = game.get_observation(state, 0)
        aug, memory = agent.augment_fn(obs_to_array(obs), memory)
        if t in ticks:
            mask = compute_valid_move_mask(obs.armies, obs.owned_cells, obs.mountains)
            out.append((aug, mask, jnp.stack([memory.opponent_army_history, memory.opponent_land_history])))
        actions = jnp.stack([decode_action(int(x), bc.PAD) for x in labels[t]])
        state = game.step(state, actions, legacy_move_priority=True)[0]
    aug, mask, temporal = out[-1]
    aug = np.array(aug)
    for (r, c, army, kind) in ((5, 5, 20, "own"), (4, 5, 43, "castle"), (5, 6, 1, "own"), (6, 5, 5, "own"),
                               (7, 5, 3, "enemy"), (5, 4, 2, "enemy")):
        aug[[0, 7, 9, 10, 11], r, c] = army, kind == "castle", kind == "castle", kind == "own", kind == "enemy"
    mask = compute_valid_move_mask(jnp.asarray(aug[0], jnp.int32), jnp.asarray(aug[10] > 0), jnp.asarray(aug[8] > 0))
    out.append((jnp.asarray(aug), mask, temporal))
    return out


def networks():
    cfg = config()
    rao = eqx.tree_deserialise_leaves(BC, build_network(cfg, jr.PRNGKey(0)))
    plain = Agent.load(str(BC), str(bc.CONFIG)).network
    return rao, plain


def test_training_masks_exactly_what_play_blocks():
    rao, plain = networks()
    assert isinstance(rao, RaoTransformer) and type(plain) is HistoryTransformer
    hits = 0
    for aug, mask, temporal in positions():
        got = np.asarray(rao._forward(aug, mask, temporal)[0])
        ref = np.asarray(plain._forward(aug, mask, temporal)[0])
        block = np.asarray(blocked(aug))
        assert (got[block] <= -1e8).all()
        np.testing.assert_array_equal(got[~block], ref[~block])
        hits += int((block[:8 * bc.GC] & (ref[:8 * bc.GC] > -1e8)).sum())  # legal moves that training leaves out
        assert int(select(jnp.asarray(got), aug)) == int(select(jnp.asarray(ref), aug))
    assert hits >= 3  # the hand-made position has hopeless hits, so the test is not vacuous


def test_sampling_never_takes_a_blocked_action():
    rao, _ = networks()
    aug, mask, temporal = positions()[-1]
    block = np.asarray(blocked(aug))
    for k in jr.split(jr.PRNGKey(0), 200):
        action = rao(aug, mask, temporal, k)[0]
        a = [int(x) for x in action]
        index = 8 * bc.GC if a[0] else (a[3] + 4 * a[4]) * bc.GC + a[1] * bc.PAD + a[2]
        assert not block[index], a


def test_observations_in_bfloat16_block_the_same():
    for aug, _, _ in positions():
        np.testing.assert_array_equal(np.asarray(blocked(aug.astype(jnp.bfloat16))), np.asarray(blocked(aug)))


def test_weights_load_both_ways(tmp_path):
    rao, plain = networks()
    eqx.tree_serialise_leaves(tmp_path / "ppo.eqx", rao)
    back = Agent.load(str(tmp_path / "ppo.eqx"), str(bc.CONFIG)).network
    for x, y in zip(jax.tree.leaves(eqx.filter(back, eqx.is_array)), jax.tree.leaves(eqx.filter(plain, eqx.is_array))):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_value_warmup_moves_only_the_value_head():
    rao, _ = networks()
    aug, mask, temporal = positions(range(0, 1))[0]
    params = eqx.filter(rao, eqx.is_array)
    opt = optimizer(config(), value_only=True)
    state = opt.init(params)

    def loss(net):
        logits, value, aux = net._forward(aug, mask, temporal)
        return jax.nn.logsumexp(logits) + aux.sum()  # touches every parameter

    grads = eqx.filter_grad(loss)(rao)
    updates, _ = opt.update(grads, state, params)
    new = eqx.apply_updates(rao, updates)
    changed = lambda f: any(not np.array_equal(np.asarray(x), np.asarray(y)) for x, y in
                            zip(jax.tree.leaves(eqx.filter(f(new), eqx.is_array)),
                                jax.tree.leaves(eqx.filter(f(rao), eqx.is_array))))
    assert changed(lambda m: m.value_head)
    for part in (lambda m: m.policy_head, lambda m: m.embedder, lambda m: m.transformer_layers,
                 lambda m: m.temporal_encoder, lambda m: m.pos_encoding):
        assert not changed(part)
