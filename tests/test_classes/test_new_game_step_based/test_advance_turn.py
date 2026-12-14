from tests.test_classes.test_new_game_step_based._helpers import make_game, make_players


class TestAdvanceTurn:
    def test_moves_to_next_active_player(self, monkeypatch):
        players = make_players(3)
        game = make_game(monkeypatch, players=players)
        game.active_players_round = list(players)
        game.current_player = players[0]

        game._advance_turn()

        assert game.current_player == players[1]

    def test_uses_first_active_player_when_current_is_invalid(self, monkeypatch):
        players = make_players(3)
        players[0].has_folded = True
        game = make_game(monkeypatch, players=players)
        game.active_players_round = list(players)
        game.current_player = players[0]

        game._advance_turn()

        assert game.current_player == players[1]
