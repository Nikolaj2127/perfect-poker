import random

from tests.test_classes.test_new_game_step_based._helpers import make_game, make_players


class TestRandomOpponent:
    def test_random_opponent_picks_only_legal_actions(self, monkeypatch):
        players = make_players(2)
        game = make_game(monkeypatch, players=players)
        game.current_player = players[0]
        game.to_call = 20
        players[0].current_bet = 10

        monkeypatch.setattr(random, "choice", lambda options: options[0])

        # Facing a bet, checking (action 0) is illegal, so the first legal option is a call.
        assert game.random_opponent() == (1, 0)
