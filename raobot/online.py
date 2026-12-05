"""Play on generals.io with a trained network and the rules in raobot.play.

The user id comes from GENERALS_USER_ID, or from a line GENERALS_USER_ID=... in .env at the repo root.

Usage:
  python -m raobot.online --lobby raozero-test     # private lobby: open the printed link to play or watch
  python -m raobot.online --1v1 --games 10         # 1v1 queue
The bot rejoins after every game until --games is reached or Ctrl+C. If the connection drops, it connects again and
rejoins (a game cut off this way is logged as "disconnected"; the server counts it as lost).
  [--server main|bot] [--username NAME] [--model checkpoints/bc_long3/bc.eqx]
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
from socketio.exceptions import ConnectionError, DisconnectedError, TimeoutError

from raobot import ROOT, bc
from raobot.play import choose

from evals.agent import Agent
from generals.core import game
from generals.core.action import compute_valid_move_mask
from generals.remote.generalsio_client import GeneralsIOClient
from networks import obs_to_array

PAD = bc.PAD
LOGS = ROOT / "checkpoints/online_logs"
GAME_SILENCE_S = 10  # the server sends a game update every half second
RETRY_S = 10


class ConnectionLost(Exception):
    """The socket dropped. socket.io reconnects by itself, but as a new session the server no longer counts as in the
    game, lobby or queue, so the bot would wait for ever: start over with a new client instead."""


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
        agent = Agent.load(str(model), str(bc.CONFIG))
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


class Client(GeneralsIOClient):
    """The upstream client, with waits that resend force start every few seconds, and a game loop that ignores
    events it does not know (upstream treats any unexpected event as a win and stops). A dropped connection raises
    ConnectionLost while waiting; in a game it ends the game as "disconnected"."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.session = self.sid

    def check(self):
        """Raise ConnectionLost if the socket dropped since connecting, even if socket.io has reconnected since."""
        if not self.connected or not self.connected_event.is_set() or self.sid != self.session:
            raise ConnectionLost

    def close(self):
        """Disconnect, or stop socket.io's reconnection attempts."""
        if self.client:
            self.client.shutdown()
            self.client = None
        self.connected = False

    def wait_for_start(self, resend=None):
        last = 0.0
        while True:
            self.check()
            if resend and time.time() - last > 5:  # resending on every event got the account banned for spam
                resend()
                last = time.time()
            try:
                event, *data = self.receive(timeout=2)
            except TimeoutError:
                continue
            except DisconnectedError:
                raise ConnectionLost
            if event == "game_start":
                self._initialize_game(data)
                return data[0]
            print(f"[{event}] {str(data)[:300]}", flush=True)  # lobby updates and errors, to see who is there

    def play(self):
        """Play one game; returns (result, data of the start event)."""
        start = self.wait_for_start(self.resend)
        self.agent.reset()
        print(f"Game started against {start['usernames'][1 - start['playerIndex']]}: {self.replay_url()}", flush=True)
        while True:
            try:
                self.check()
                event, *data = self.receive(timeout=GAME_SILENCE_S)
            except (ConnectionLost, DisconnectedError, TimeoutError):
                print(f"Connection lost during the game ({self.connected=}, {self.connected_event.is_set()=})",
                      flush=True)
                return "disconnected", start
            if event == "game_update":
                self.game_state.update(data[0])
                obs = self.game_state.get_observation()
                if max(obs.armies.shape) > PAD:  # the network only takes maps up to PAD x PAD
                    print(f"Map {obs.armies.shape} is larger than {PAD}: leaving (counts as a loss)")
                    self.emit("leave_game")
                    return "left (map too large)", start
                action = self._generate_action(obs)
                if action:
                    self.emit("attack", action)
            elif event in ("game_won", "game_lost"):
                self.emit("leave_game")
                return event[5:], start

    def replay_url(self):
        return f"https://{'' if self.public_server else 'bot.'}generals.io/replays/{self.replay_id}"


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
    if "GENERALS_USER_ID" not in os.environ and (ROOT / ".env").exists():
        for line in (ROOT / ".env").read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "GENERALS_USER_ID":
                return value.strip()
    if "GENERALS_USER_ID" not in os.environ:
        raise SystemExit("Set GENERALS_USER_ID (or put GENERALS_USER_ID=... in .env)")
    return os.environ["GENERALS_USER_ID"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--lobby", help="private lobby id")
    where.add_argument("--1v1", dest="queue", action="store_true", help="1v1 queue")
    ap.add_argument("--server", choices=("main", "bot"), default="main", help="generals.io or bot.generals.io")
    ap.add_argument("--games", type=int, default=0, help="stop after this many games (default: keep playing until Ctrl+C)")
    ap.add_argument("--username", help="set the account's username first (bot server: must start with [Bot])")
    ap.add_argument("--model", default=str(ROOT / "checkpoints/bc_long3/bc.eqx"))
    a = ap.parse_args()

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
                join = lambda: client.emit("join_1v1", (client.user_id, client.bot_key))
                client.resend = None
            else:
                join = lambda: client.emit("join_private", (a.lobby, client.user_id, client.bot_key))
                client._queue_id = a.lobby
                client.resend = lambda: client.emit("set_force_start", (a.lobby, True))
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
