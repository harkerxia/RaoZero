"""Rules of raobot.play.select on hand-made boards."""
import jax.numpy as jnp
import numpy as np
import pytest

from raobot import settings
from raobot.policy import OPENING, select

UP, DOWN, LEFT, RIGHT = range(4)


def index(direction, r, c, half=False):
    return (direction + 4 * half) * settings.GC + r * settings.PAD + c


def board(**cells):
    """Observation with the given cells, each name=(r, c, army)."""
    obs = np.zeros((38, settings.PAD, settings.PAD), np.float32)
    for name, (r, c, army) in cells.items():
        obs[0, r, c] = army
        obs[10, r, c] = name == "own"
        obs[11, r, c] = name in ("general", "enemy")
        obs[6, r, c] = name == "general"
        obs[7, r, c] = name == "castle"
        obs[9, r, c] = name == "castle"
    return obs


def pick(obs, scores):
    logits = np.full(9 * settings.GC, -1e9, np.float32)
    logits[8 * settings.GC:] = -20
    for i, s in scores.items():
        logits[i] = s
    return int(select(jnp.asarray(logits), jnp.asarray(obs)))


@pytest.mark.parametrize("dr,dc,direction", [(-1, 0, UP), (1, 0, DOWN), (0, -1, LEFT), (0, 1, RIGHT)])
def test_captures_general_in_every_direction(dr, dc, direction):
    obs = board(own=(5, 5, 20), general=(5 + dr, 5 + dc, 18))
    legal = {index(d, 5, 5): 5 for d in range(4) if d != direction}
    assert pick(obs, legal | {index(direction, 5, 5): -10, 8 * settings.GC: 9}) == index(direction, 5, 5)


def test_general_needs_more_army_and_a_legal_move():
    obs = board(own=(5, 5, 20), general=(4, 5, 19))  # sends 19, ties: no capture
    assert pick(obs, {index(UP, 5, 5): -1, index(DOWN, 5, 5): 3}) == index(DOWN, 5, 5)
    obs = board(own=(5, 5, 21), general=(4, 5, 18))
    assert pick(obs, {index(DOWN, 5, 5): 3}) == index(DOWN, 5, 5)  # capturing is not in the legal moves


def test_remembered_general_is_not_a_target():
    obs = board(own=(5, 5, 50), general=(4, 5, 0))
    obs[11, 4, 5] = 0  # in fog: only the memory channel is set
    assert pick(obs, {index(UP, 5, 5): -1, index(DOWN, 5, 5): 3}) == index(DOWN, 5, 5)


def test_no_hopeless_castle_hit():
    up, down = index(UP, 5, 5), index(DOWN, 5, 5)
    for army, expect in ((32, down), (44, down), (45, up)):  # castle 43: sends 31, 43, 44
        assert pick(board(own=(5, 5, army), castle=(4, 5, 43)), {up: 5, down: 1}) == expect
    half = index(UP, 5, 5, half=True)
    assert pick(board(own=(5, 5, 80), castle=(4, 5, 43)), {half: 5, down: 1}) == down  # half sends 40
    assert pick(board(own=(5, 5, 90), castle=(4, 5, 43)), {half: 5, down: 1}) == half  # half sends 45


def test_other_targets_are_not_blocked():
    up, down = index(UP, 5, 5), index(DOWN, 5, 5)
    obs = board(own=(5, 5, 3), enemy=(4, 5, 43))
    assert pick(obs, {up: 5, down: 1}) == up
    obs[7, 4, 5] = 1  # an enemy-owned castle is not neutral
    assert pick(obs, {up: 5, down: 1}) == up


def test_no_hopeless_hit_on_small_enemy_cells():
    up, down, half = index(UP, 5, 5), index(DOWN, 5, 5), index(UP, 5, 5, half=True)
    for own, enemy, expect in ((2, 1, down), (3, 2, down), (3, 1, up), (4, 3, down), (5, 3, up), (2, 4, up)):
        # sends own - 1; blocked when that does not take a cell of 3 or less (4 or more may be a trade)
        assert pick(board(own=(5, 5, own), enemy=(4, 5, enemy)), {up: 5, down: 1}) == expect, (own, enemy)
    assert pick(board(own=(5, 5, 4), enemy=(4, 5, 2)), {half: 5, down: 1}) == down  # half sends 2
    assert pick(board(own=(5, 5, 6), enemy=(4, 5, 2)), {half: 5, down: 1}) == half  # half sends 3


def after_opening(obs, tick=OPENING):
    obs[14] = tick
    return obs


def test_no_pass_after_the_opening():
    moves = {index(UP, 5, 5): 0.0, index(DOWN, 5, 5): -0.1}
    pass_ = {8 * settings.GC: 5.0}  # P(pass) 0.99
    assert pick(after_opening(board(own=(5, 5, 20)), OPENING - 1), moves | pass_) == 8 * settings.GC
    assert pick(after_opening(board(own=(5, 5, 20))), moves | pass_) == index(UP, 5, 5)
    assert pick(after_opening(board(own=(5, 5, 20)), 300), moves | pass_) == index(UP, 5, 5)


def test_passes_when_no_move_is_left():
    assert pick(after_opening(board(own=(5, 5, 1))), {8 * settings.GC: -1.0}) == 8 * settings.GC  # no legal move
    obs = after_opening(board(own=(5, 5, 2), enemy=(4, 5, 1)))
    assert pick(obs, {index(UP, 5, 5): 5, 8 * settings.GC: -1.0}) == 8 * settings.GC  # the only move is hopeless


def test_board_edges_do_not_wrap_around():
    obs = board(own=(0, 5, 50), general=(settings.PAD - 1, 5, 1))
    assert pick(obs, {index(DOWN, 0, 5): 3, index(RIGHT, 0, 5): 1}) == index(DOWN, 0, 5)


def test_pass_rule():
    obs = board(own=(5, 5, 20))
    moves = {index(UP, 5, 5): 0.0, index(DOWN, 5, 5): -0.1}
    assert pick(obs, moves | {8 * settings.GC: 5.0}) == 8 * settings.GC  # P(pass) 0.99
    assert pick(obs, moves | {8 * settings.GC: 2.5}) == 8 * settings.GC  # 0.86
    assert pick(obs, moves | {8 * settings.GC: 1.5}) == index(UP, 5, 5)  # 0.70: argmax passes, the rule moves
    assert pick(obs, moves | {8 * settings.GC: 0.5}) == index(UP, 5, 5)  # 0.46
