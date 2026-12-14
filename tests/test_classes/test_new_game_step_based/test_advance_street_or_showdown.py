from src.classes.game.gameState import GameState
from src.classes.game.game_status import GameStatus

from tests.test_classes.test_new_game_step_based._helpers import make_game, make_players


class TestAdvanceStreetOrShowdown:
    def test_advances_to_next_street_when_not_all_in(self, monkeypatch):
        players = make_players(3)
        game = make_game(monkeypatch, players=players)
        game.active_players_round = list(players)
        game.state = GameState.PREFLOP

        monkeypatch.setattr(game, "draw_cards", lambda: None)
        monkeypatch.setattr(game, "_set_starting_player_for_state", lambda state: setattr(game, "current_player", players[0]))

        result = game._advance_street_or_showdown()

        assert result is None
        assert game.state == GameState.FLOP
        assert game.status == GameStatus.STREET_ADVANCED

    def test_all_in_path_runs_showdown_and_finalize(self, monkeypatch):
        players = make_players(2)
        game = make_game(monkeypatch, players=players)
        game.active_players_round = list(players)
        game.state = GameState.TURN
        players[0].is_all_in = True
        players[1].is_all_in = True

        monkeypatch.setattr(game, "draw_cards", lambda: None)
        monkeypatch.setattr(game, "build_side_pots", lambda: None)
        monkeypatch.setattr(game, "showdown", lambda: [players[0]])
        monkeypatch.setattr(game, "_finalize_hand", lambda: setattr(game, "status", GameStatus.HAND_WON))

        result = game._advance_street_or_showdown()

        assert result is None
        assert game.hand_active is False
        assert game.status == GameStatus.HAND_WON
