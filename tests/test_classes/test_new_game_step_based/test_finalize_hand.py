from src.classes.game.game_status import GameStatus

from tests.test_classes.test_new_game_step_based._helpers import make_game, make_players


class TestFinalizeHand:
    def test_sets_game_over_when_player_zero_is_busted(self, monkeypatch):
        players = make_players(2)
        game = make_game(monkeypatch, players=players)
        players[0].stack = 0
        game.players = players

        game._finalize_hand()

        assert game.status == GameStatus.GAME_OVER

    def test_sets_game_won_when_only_player_zero_remains(self, monkeypatch):
        players = make_players(2)
        game = make_game(monkeypatch, players=players)
        players[1].stack = 0
        game.players = players
        game.active_players_game = [players[0]]

        game._finalize_hand()

        assert game.status == GameStatus.GAME_WON

    def test_sets_hand_won_when_player_zero_is_in_winners(self, monkeypatch):
        players = make_players(2)
        game = make_game(monkeypatch, players=players)
        game.players = players
        game.active_players_game = list(players)
        game.winners = [players[0]]

        game._finalize_hand()

        assert game.status == GameStatus.HAND_WON
