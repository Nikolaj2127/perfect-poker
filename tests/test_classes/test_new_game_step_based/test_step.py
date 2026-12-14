from src.classes.game.game_status import GameStatus

from tests.test_classes.test_new_game_step_based._helpers import make_game, make_players


class TestStep:
    def test_sets_awaiting_action_when_no_current_player(self, monkeypatch):
        game = make_game(monkeypatch)
        game.current_player = None

        game.step((0, 0))

        assert game.status == GameStatus.AWAITING_ACTION

    def test_uses_random_opponent_for_random_players(self, monkeypatch):
        players = make_players(2, types=["random", "player"])
        game = make_game(monkeypatch, players=players)
        game.current_player = players[0]
        game.hand_active = True

        monkeypatch.setattr(game, "random_opponent", lambda: (0, 0))
        monkeypatch.setattr(game, "evaluate_action", lambda action: None)
        monkeypatch.setattr(game, "_advance_turn", lambda: None)
        monkeypatch.setattr(game, "_betting_round_complete", lambda: False)

        game.step((0, 0))

        assert game.current_player == players[0]
