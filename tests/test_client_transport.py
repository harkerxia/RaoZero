"""Exercise the real Socket.IO transport against a local server, never generals.io."""
from socketserver import ThreadingMixIn
import threading
from wsgiref.simple_server import WSGIServer, WSGIRequestHandler, make_server

import pytest
import socketio

from raobot.remote import client as session


class Server(ThreadingMixIn, WSGIServer):
    daemon_threads = True


class QuietHandler(WSGIRequestHandler):
    def log_message(self, *args):
        pass


@pytest.mark.parametrize("event,payload", [
    ("join_1v1", ("test-user", "test-nbk", None, None, True)),
    ("join_private", ("test-room", "test-user", "test-nbk", None)),
])
def test_registration_queue_attack_and_leave_over_real_transport(monkeypatch, event, payload):
    sio = socketio.Server(async_mode="threading", allow_upgrades=False)
    calls, finished = [], threading.Event()

    def username(sid, *args):
        calls.append(("set_username", args))

    def join(sid, *args):
        calls.append((event, args))
        sio.emit("game_start", dict(usernames=["a", "b"], playerIndex=0, replay_id="local"), to=sid)
        # 3x3 map; player 0 owns the centre, player 1 owns the top-left.
        board = [3, 3, 1, 0, 0, 0, 5, 0, 0, 0, 0, 1, -1, -1, -1, 0, -1, -1, -1, -1]
        sio.emit("game_update", dict(turn=1, map_diff=[0, len(board), *board], cities_diff=[0, 0],
                                     generals=[4, 0], scores=[dict(i=0, tiles=1, total=5),
                                                              dict(i=1, tiles=1, total=1)]), to=sid)
        sio.emit("game_won", {}, to=sid)

    def attack(sid, *args):
        calls.append(("attack", args))

    def leave(sid, *args):
        calls.append(("leave_game", args))
        finished.set()

    sio.on("set_username", username)
    sio.on(event, join)
    sio.on("attack", attack)
    sio.on("leave_game", leave)
    httpd = make_server("127.0.0.1", 0, socketio.WSGIApp(sio), server_class=Server,
                        handler_class=QuietHandler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(session, "PUBLIC_ENDPOINT", f"http://127.0.0.1:{httpd.server_port}")

    class Agent:
        def reset(self):
            pass

        def act(self, obs):
            return [0, 1, 1, 0, 0]

    client = session.Client(Agent(), "test-user", public_server=True, bot_key="test-nbk")
    try:
        client.resend = None
        client.register_agent("test-name")
        if event == "join_1v1":
            client.join_1v1_queue()
        else:
            client.join_private_lobby("test-room")
        result, _ = client.play()
        assert result == "won"
        assert finished.wait(5), "server did not receive leave_game"
        assert calls == [("set_username", ("test-user", "test-name", "test-nbk", None)),
                         (event, payload), ("attack", (4, 1, 0)), ("leave_game", ())]
    finally:
        client.close()
        sio.shutdown()
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)
