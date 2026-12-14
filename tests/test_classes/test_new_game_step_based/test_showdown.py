from unittest.mock import patch

from tests.test_classes.test_new_game_step_based._helpers import make_game, make_players


class TestShowdown:
    def test_showdown_distributes_pots_by_best_score_within_each_pot(self, monkeypatch):
        players = make_players(3)
        game = make_game(monkeypatch, players=players)
        game.active_players_round = list(players)
        game.cards_on_table = []
        game.pots = [
            [90, [players[0], players[1], players[2]]],
            [40, [players[1], players[2]]],
        ]

        with patch("src.classes.new_game_step_based.evaluate_best_hand", side_effect=[(3, 14), (1, 13), (0, 9)]):
            winners = game.showdown()

        assert winners == [players[0], players[1]]
        assert players[0].stack == 590
        assert players[1].stack == 540
        assert players[2].stack == 500
