from src.classes.game.game_status import GameStatus

from tests.test_classes.test_new_game_step_based._helpers import make_game, make_players


class TestEvaluateAction:
    def test_check_marks_had_turn_when_allowed(self, monkeypatch):
        players = make_players(2)
        game = make_game(monkeypatch, players=players)
        game.current_player = players[0]
        game.to_call = 0
        players[0].current_bet = 0

        game.evaluate_action((0, 0))

        assert players[0].had_turn is True
        assert players[0].has_folded is False

    def test_illegal_check_is_reported_and_does_not_fold(self, monkeypatch):
        players = make_players(2)
        game = make_game(monkeypatch, players=players)
        game.current_player = players[0]
        game.to_call = 20
        players[0].current_bet = 0

        game.evaluate_action((0, 0))

        assert game.status == GameStatus.ILLEGAL_MOVE
        assert players[0].has_folded is False

    def test_call_updates_to_call_and_stack(self, monkeypatch):
        players = make_players(2)
        game = make_game(monkeypatch, players=players)
        game.current_player = players[0]
        game.to_call = 20
        players[0].current_bet = 10

        game.evaluate_action((1, 0))

        assert players[0].current_bet == 20
        assert players[0].stack == 490
        assert game.to_call == 20
