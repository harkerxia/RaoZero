"""Play on generals.io with a trained network and the rules in raobot.policy.

The user id comes from GENERALS_USER_ID, or from a line GENERALS_USER_ID=... in .env at the repo root.

Usage:
  python -m raobot.remote.online --lobby raozero-test     # private lobby: open the printed link to play or watch
  python -m raobot.remote.online --1v1 --games 10         # 1v1 queue
The bot rejoins after every game until --games is reached or Ctrl+C. If the connection drops, it connects again and
rejoins (a game cut off this way is logged as "disconnected"; the server counts it as lost).
  [--server main|bot] [--username NAME] [--model checkpoints/ppo/ppo1/best.eqx | --bc]
"""
import os

# Quiet console; must be set before jax loads. Set them in the shell to override.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import argparse
import json
import pickle
import time
from datetime import datetime

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from socketio.exceptions import ConnectionError

from raobot.settings import ROOT, PAD, CONFIG, DEFAULT_MODEL, BC_MODEL, DEFAULT_LOBBY, credential
from raobot.upstream import activate

activate()
from raobot.policy import choose
from raobot.remote.client import Client, ConnectionLost

from evals.agent import Agent
from generals.core import game
from generals.core.action import compute_valid_move_mask
from networks import obs_to_array

LOGS = ROOT / "checkpoints/logs/online"
RETRY_S = 10


def pad(obs):
    """An observation of the real map, padded to PAD x PAD as the simulator pads: mountains outside the map,
    seen as mountains within sight (3x3 around owned cells) and as structures in fog beyond it."""
    h, w = obs.armies.shape

    def grid(x, dtype=bool):
        g = np.zeros((PAD, PAD), dtype)
        g[:h, :w] = np.asarray(x)
        return jnp.asarray(g)

    own = grid(obs.owned_cells)
    outside = jnp.ones((PAD, PAD), bool).at[:h, :w].set(False)
    seen = game.get_visibility(own)
    scalar = lambda x: jnp.asarray(x, jnp.int32)
    return obs._replace(
        armies=grid(obs.armies, np.int32), generals=grid(obs.generals), castles=grid(obs.castles),
        mountains=grid(obs.mountains) | (outside & seen), neutral_cells=grid(obs.neutral_cells), owned_cells=own,
        opponent_cells=grid(obs.opponent_cells), fog_cells=grid(obs.fog_cells),
        structures_in_fog=grid(obs.structures_in_fog) | (outside & ~seen),
        owned_land_count=scalar(obs.owned_land_count), owned_army_count=scalar(obs.owned_army_count),
        opponent_land_count=scalar(obs.opponent_land_count), opponent_army_count=scalar(obs.opponent_army_count),
        timestep=scalar(obs.timestep), allied_cells=jnp.zeros((PAD, PAD), bool),
        allied_land_count=scalar(0), allied_army_count=scalar(0))


class Bot:
    """Same per-tick steps as the play window: observation -> AverageJoe input with history -> choose."""

    def __init__(self, model):
        agent = Agent.load(str(model), str(CONFIG))
        self.network, self.augment, self.init_memory = agent.network, agent.augment_fn, agent.init_obs_state_fn
        self.step = eqx.filter_jit(self._step)
        self.reset()

    def _step(self, network, obs, memory):
        arr = obs_to_array(obs)
        mask = compute_valid_move_mask(obs.armies, obs.owned_cells, obs.mountains)
        aug, memory = self.augment(arr, memory)
        temporal = jnp.stack([memory.opponent_army_history, memory.opponent_land_history])
        return choose(network, aug, mask, temporal), memory, (arr, aug, mask, temporal)

    def reset(self):
        self.memory, self.log = self.init_memory(PAD, PAD), []

    def act(self, obs):
        """[pass, row, col, direction, half] for an unpadded observation; every tick is logged."""
        start = time.time()
        padded = pad(obs)
        action, self.memory, (arr, aug, mask, temporal) = self.step(self.network, padded, self.memory)
        action = np.asarray(action)
        self.log.append(dict(
            turn=len(self.log) + 1, map_size=obs.armies.shape, dt_ms=1000 * (time.time() - start),
            **{f"raw_{k}": np.asarray(v).item() if np.ndim(v) == 0 else np.asarray(v)
               for k, v in padded._asdict().items() if not k.startswith("allied")},
            raw_cities=np.asarray(padded.castles), obs_arr=np.asarray(arr), obs_augmented=np.asarray(aug),
            mask=np.asarray(mask), temporal=np.asarray(temporal), action=action))
        return action


def save(bot, client, result, start, server):
    LOGS.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(LOGS / f"game_{ts}_{client.replay_id}.pkl", "wb") as f:
        pickle.dump(bot.log, f)
    dt = [e["dt_ms"] for e in bot.log[1:]] or [0]  # the first tick may include compiling
    row = dict(time=ts, server=server, replay=client.replay_url(), result=result, ticks=len(bot.log),
               opponent=start["usernames"][1 - start["playerIndex"]], ms_mean=round(float(np.mean(dt)), 1),
               ms_max=round(float(np.max(dt)), 1), stars=getattr(client.game_state, "stars", None))
    with open(LOGS / "results.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"{result} after {len(bot.log)} ticks vs {row['opponent']} | step {row['ms_mean']} ms (max {row['ms_max']}) | "
          f"{row['replay']}", flush=True)


def user_id():
    return credential("GENERALS_USER_ID")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target", nargs="?", help="private room or game count (legacy shell syntax)")
    ap.add_argument("count", nargs="?", type=int, help="game count after a room")
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--lobby", help="private lobby id")
    where.add_argument("--1v1", dest="queue", action="store_true", help="1v1 queue")
    ap.add_argument("--server", choices=("main", "bot"), default="main", help="generals.io or bot.generals.io")
    ap.add_argument("--games", type=int, default=0, help="stop after this many games (default: keep playing until Ctrl+C)")
    ap.add_argument("--username", help="set the account's username first (bot server: must start with [Bot])")
    model = ap.add_mutually_exclusive_group()
    model.add_argument("--model", default=str(DEFAULT_MODEL))
    model.add_argument("--bc", action="store_true", help="use the frozen BC model")
    a = ap.parse_intermixed_args(argv)
    if a.target:
        if a.target.isdecimal():
            if a.count is not None:
                ap.error("a game count cannot be followed by another count")
            a.games = int(a.target)
        else:
            if a.lobby is not None or a.queue:
                ap.error("a positional room cannot be combined with --lobby or --1v1")
            a.lobby = a.target
    if a.count is not None:
        a.games = a.count
    if a.games < 0:
        ap.error("game count must be non-negative")
    if not a.queue and a.lobby is None:
        a.lobby = DEFAULT_LOBBY
    if a.bc:
        a.model = str(BC_MODEL)

    return a


def main():
    a = parse_args()
    bot = Bot(a.model)
    print("Warming up JIT...", end=" ", flush=True)
    bot.act(game.get_observation(game.create_initial_state(jnp.full((18, 20), 0, jnp.int32).at[0, 0].set(1)
                                                           .at[17, 19].set(2)), 0))
    print("done.", flush=True)

    played, named = 0, False
    while not a.games or played < a.games:  # one pass per connection
        try:
            client = Client(bot, user_id(), public_server=a.server == "main")
        except ConnectionError as e:
            print(f"Could not connect ({e}); retrying in {RETRY_S} s", flush=True)
            time.sleep(RETRY_S)
            continue
        try:
            if a.username and not named:
                client.register_agent(a.username)
                named = True
            if a.queue:
                join = client.join_1v1_queue
                client.resend = None
            else:
                join = lambda: client.join_private_lobby(a.lobby)
                client.resend = lambda: client.force_start(a.lobby)
                print(f"Lobby: https://{'' if client.public_server else 'bot.'}generals.io/games/{a.lobby}", flush=True)
            while not a.games or played < a.games:
                join()  # after a game too: back into the same lobby or queue
                result, start = client.play()
                save(bot, client, result, start, a.server)
                played += 1
                if result == "disconnected":
                    raise ConnectionLost
        except ConnectionLost:
            print(f"Connection lost; reconnecting in {RETRY_S} s", flush=True)
            time.sleep(RETRY_S)
        finally:
            client.close()


if __name__ == "__main__":
    main()
