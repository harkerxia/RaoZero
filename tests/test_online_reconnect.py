"""raobot.remote.online after a dropped connection: a game cut off ends as "disconnected", a drop while waiting raises
ConnectionLost, and the main loop connects again and keeps playing."""
import sys
import threading

import pytest
from socketio.exceptions import TimeoutError

from raobot.remote import online
from raobot.remote import client as session
from raobot.remote.protocol import Protocol
from raobot.remote.online import Client, ConnectionLost


class Socket:
    """socketio.Client stand-in: only the session id matters here."""
    def __init__(self, sid="a"):
        self.sid, self.shut = sid, False

    def get_sid(self, namespace=None):
        return self.sid

    def shutdown(self):
        self.shut = True


def client(events=(), sid_now="a"):
    """A Client in a game against "x", connected as session "a"; receive() hands out events, then times out."""
    c = Client.__new__(Client)  # no connection
    c.client, c.namespace, c.session, c.connected = Socket(sid_now), "/", "a", True
    c.connected_event = threading.Event()
    c.connected_event.set()
    queue = list(events)
    c.receive = lambda timeout=None: queue.pop(0) if queue else (_ for _ in ()).throw(TimeoutError())
    c.agent = type("A", (), {"reset": lambda self: None})()
    c.resend = None
    c.wait_for_start = lambda resend=None: {"usernames": ["bot", "x"], "playerIndex": 0}
    c._replay_id, c.public_server = "r", True
    return c


def test_silence_in_a_game_ends_it_as_disconnected(monkeypatch):
    monkeypatch.setattr(session, "GAME_SILENCE_S", 0)
    assert client().play()[0] == "disconnected"


def test_a_reconnected_session_ends_the_game_as_disconnected():
    c = client(events=[["game_lost"]], sid_now="b")  # socket.io reconnected as a new session
    assert c.play()[0] == "disconnected"


def test_a_game_still_ends_normally():
    c = client(events=[["chat_message", {}], ["game_won"]])
    c.emit = lambda *args: None
    assert c.play()[0] == "won"


@pytest.mark.parametrize("how", ["dropped", "reconnected"])
def test_a_drop_while_waiting_raises(how):
    c = client(sid_now="b" if how == "reconnected" else "a")
    if how == "dropped":
        c.connected_event.clear()
    del c.wait_for_start  # the real one
    with pytest.raises(ConnectionLost):
        c.wait_for_start()


def test_close_stops_the_socket():
    c = client()
    socket = c.client
    c.close()
    assert socket.shut and c.client is None and not c.connected


def test_main_connects_again_and_keeps_playing(monkeypatch):
    results = iter(["won", "disconnected", "lost"])
    made, saved = [], []

    class Fake(Protocol):
        def __init__(self, *args, **kwargs):
            self.user_id, self.bot_key, self.closed = "u", "k", False
            made.append(self)

        def emit(self, *args):
            pass

        def play(self):
            return next(results), {}

        def close(self):
            self.closed = True

    class FakeBot:
        def __init__(self, model):
            pass

        def act(self, obs):
            pass

    monkeypatch.setattr(online, "Client", Fake)
    monkeypatch.setattr(online, "Bot", FakeBot)
    monkeypatch.setattr(online, "user_id", lambda: "u")
    monkeypatch.setattr(online, "save", lambda bot, c, result, start, server: saved.append(result))
    monkeypatch.setattr(online, "RETRY_S", 0)
    monkeypatch.setattr(sys, "argv", ["online", "--1v1", "--games", "3"])
    online.main()
    assert saved == ["won", "disconnected", "lost"]
    assert len(made) == 2 and all(c.closed for c in made)
