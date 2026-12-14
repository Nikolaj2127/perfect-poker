from tests.test_classes.test_new_game_step_based._helpers import make_game, make_players


class TestOpponentTurnsUntilPlayer:
    def test_runs_until_current_player_is_human(self, monkeypatch):
        players = make_players(2, types=["ai", "player"])
        game = make_game(monkeypatch, players=players)
        game.hand_active = True
        game.current_player = players[0]

        calls = []

        def fake_step(action):
            calls.append(action)
            game.current_player = players[1]

        monkeypatch.setattr(game, "step", fake_step)

        game.opponent_turns_until_player()

        assert calls == [None]
        assert game.current_player == players[1]
