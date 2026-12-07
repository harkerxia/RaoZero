"""Protocol payloads are tested by ordinary imports, without JAX or a live connection."""
import unittest

from raobot.remote.protocol import Protocol


class Recorder(Protocol):
    user_id = "user"
    bot_key = "nbk"

    def __init__(self):
        self.calls = []

    def emit(self, *args):
        self.calls.append(args)

    def receive(self, *args, **kwargs):
        raise AssertionError("Protocol methods must never consume session events")


CASES = (
    ("register_agent", ("name",), "set_username", ("user", "name", "nbk", None)),
    ("join_private_lobby", ("room",), "join_private", ("room", "user", "nbk", None)),
    ("join_1v1_queue", (), "join_1v1", ("user", "nbk", None, None, True)),
    ("join_1v1_queue", (False,), "join_1v1", ("user", "nbk", None, None, False)),
    ("join_ffa_queue", (), "play", ("user", "nbk", None, None)),
    ("join_team_queue", (), "join_team", (None, "user", "nbk", None, None)),
    ("join_team_queue", ("team",), "join_team", ("team", "user", "nbk", None, None)),
    ("play_big_team_queue", (), "play_big_team", ("user", "nbk", None, None)),
    ("join_big_team_queue", ("team",), "join_big_team", ("team", "user", "nbk", None, None)),
)


class ProtocolTests(unittest.TestCase):
    def test_all_queue_payloads(self):
        for method, args, event, expected in CASES:
            with self.subTest(method=method, args=args):
                sender = Recorder()
                getattr(sender, method)(*args)
                self.assertEqual(sender.calls, [(event, expected)])

    def test_detection_key_and_color_are_applied_in_protocol_order(self):
        for method, args, event, _ in CASES:
            with self.subTest(method=method, args=args):
                sender = Recorder()
                sender.detection_key, sender.color = "test-detection", "test-color"
                getattr(sender, method)(*args)
                payload = sender.calls[0][1]
                key_index = 4 if event in ("join_team", "join_big_team") else 3
                self.assertEqual(payload[key_index], "test-detection")
                if event in ("play", "join_1v1", "join_team", "play_big_team", "join_big_team"):
                    self.assertEqual(payload[key_index - 1], "test-color")

    def test_control_events_do_not_gain_detection_key_arguments(self):
        cases = (("cancel", (), ("cancel",)), ("undo_move", (), ("undo_move",)),
                 ("clear_moves", (), ("clear_moves",)), ("surrender", (), ("surrender",)),
                 ("leave_game", (), ("leave_game",)), ("ping_tile", (12,), ("ping_tile", 12)),
                 ("force_start", ("room",), ("set_force_start", ("room", True))),
                 ("attack", ((1, 2, 0),), ("attack", (1, 2, 0))))
        for method, args, expected in cases:
            with self.subTest(method=method):
                sender = Recorder()
                getattr(sender, method)(*args)
                self.assertEqual(sender.calls, [expected])


if __name__ == "__main__":
    unittest.main()
