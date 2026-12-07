"""Game sessions and connection health. Protocol payloads live in raobot.remote.protocol."""
import time

from socketio import SimpleClient
from socketio.exceptions import DisconnectedError, TimeoutError

from raobot.settings import PAD, PUBLIC_ENDPOINT, BOT_ENDPOINT, credential
from raobot.remote.protocol import Protocol
from raobot.remote.state import GeneralsIOstate

GAME_SILENCE_S = 10
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))


class ConnectionLost(Exception):
    """The session dropped, including a socket.io reconnect under a different session id."""


class Client(Protocol, SimpleClient):
    """The sole Socket.IO receive loop: wait, decode observations, act, and detect session loss.
    Protocol methods only send requests. A dropped connection raises ConnectionLost while waiting;
    in a game it ends the game as "disconnected"."""

    def __init__(self, agent, user_id, public_server=False, bot_key=None):
        SimpleClient.__init__(self)
        self.agent, self.user_id, self.public_server = agent, user_id, public_server
        self.bot_key = credential("GENERALS_BOT_KEY") if bot_key is None else bot_key
        self._queue_id, self._replay_id, self._status = "", "", "off"
        self.connect(PUBLIC_ENDPOINT if public_server else BOT_ENDPOINT)
        self.session = self.sid

    @property
    def queue_id(self):
        return self._queue_id

    @property
    def replay_id(self):
        return self._replay_id

    @property
    def status(self):
        return self._status

    def _initialize_game(self, data):
        start = data[0]
        if len(start["usernames"]) != 2:
            raise ValueError("This policy supports 1v1 games only")
        self.game_state = GeneralsIOstate(start)
        self._replay_id, self._status = start["replay_id"], "game"

    def _generate_action(self, observation):
        action = self.agent.act(observation)
        if action[0]:
            return None
        _, r, c, direction, half = (int(x) for x in action)
        dr, dc = DIRECTIONS[direction]
        width = self.game_state.map[0]
        return (r * width + c, (r + dr) * width + c + dc, half)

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
        getattr(self.agent, "reset", lambda: None)()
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
                    self.leave_game()
                    return "left (map too large)", start
                action = self._generate_action(obs)
                if action:
                    self.attack(action)
            elif event in ("game_won", "game_lost"):
                self.leave_game()
                return event[5:], start

    def replay_url(self):
        return f"https://{'' if self.public_server else 'bot.'}generals.io/replays/{self.replay_id}"
