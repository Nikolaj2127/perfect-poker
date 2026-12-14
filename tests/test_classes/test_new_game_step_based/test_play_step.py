from src.classes.game.game_status import GameStatus

from tests.test_classes.test_new_game_step_based._helpers import make_game, make_players


class TestPlayStep:
    def test_returns_terminal_tuple_when_game_is_over(self, monkeypatch):
        players = make_players(2)
        game = make_game(monkeypatch, players=players)
        game.status = GameStatus.GAME_OVER
        game.cards_on_table = []
        game.winners = []
        monkeypatch.setattr(game, "step", lambda action: None)
        monkeypatch.setattr(game, "opponent_turns_until_player", lambda *args, **kwargs: None)
        monkeypatch.setattr(game, "_compute_terminal_reward", lambda *args, **kwargs: 2.0)

        done, reward, status = game.play_step((0, 0), action_idx=0)

        assert done is True
        assert reward == 2.0
        assert status == GameStatus.GAME_OVER
