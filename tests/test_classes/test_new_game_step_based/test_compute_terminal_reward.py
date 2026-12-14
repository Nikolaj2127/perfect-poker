from src.classes.game.game_status import GameStatus

from tests.test_classes.test_new_game_step_based._helpers import make_game, make_players


class TestComputeTerminalReward:
    def test_game_over_costs_one_when_equity_is_unchanged(self, monkeypatch):
        players = make_players(2)
        game = make_game(monkeypatch, players=players)
        game.players[0].stack = 500
        game._hand_start_stack = 500

        reward = game._compute_terminal_reward([], False, GameStatus.GAME_OVER)

        assert reward == -1.0
