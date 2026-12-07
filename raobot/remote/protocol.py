"""Socket.IO commands. Methods only send; the session owns every receive and game event."""
from raobot.settings import ALLOW_BOT


class Protocol:
    """Mixin for a sender with emit(), user_id and bot_key. Payload order follows main.js."""
    detection_key = None
    color = None

    def register_agent(self, username):
        self.emit("set_username", (self.user_id, username, self.bot_key, self.detection_key))

    def join_private_lobby(self, lobby_id):
        self._queue_id, self._status = lobby_id, "lobby"
        self.emit("join_private", (lobby_id, self.user_id, self.bot_key, self.detection_key))

    def join_1v1_queue(self, allow_bot=ALLOW_BOT):
        self._status = "queue"
        self.emit("join_1v1", (self.user_id, self.bot_key, self.color, self.detection_key, allow_bot))

    def join_ffa_queue(self):
        self._status = "queue"
        self.emit("play", (self.user_id, self.bot_key, self.color, self.detection_key))

    def join_team_queue(self, team_id=None):
        self._status = "queue"
        self.emit("join_team", (team_id, self.user_id, self.bot_key, self.color, self.detection_key))

    def play_big_team_queue(self):
        self._status = "queue"
        self.emit("play_big_team", (self.user_id, self.bot_key, self.color, self.detection_key))

    def join_big_team_queue(self, team_id):
        self._status = "queue"
        self.emit("join_big_team", (team_id, self.user_id, self.bot_key, self.color, self.detection_key))

    def force_start(self, lobby_id, enabled=True):
        self.emit("set_force_start", (lobby_id, enabled))

    def attack(self, action):
        self.emit("attack", action)

    def leave_game(self):
        self._status = "off"
        self.emit("leave_game")

    def cancel(self):
        self._status = "off"
        self.emit("cancel")

    def undo_move(self):
        self.emit("undo_move")

    def clear_moves(self):
        self.emit("clear_moves")

    def ping_tile(self, tile_index):
        self.emit("ping_tile", tile_index)

    def surrender(self):
        self.emit("surrender")
