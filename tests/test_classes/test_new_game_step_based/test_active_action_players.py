from tests.test_classes.test_new_game_step_based._helpers import make_game, make_players


class TestActiveActionPlayers:
    def test_filters_folded_all_in_and_broke_players(self, monkeypatch):
        players = make_players(4)
        players[1].has_folded = True
        players[2].is_all_in = True
        players[3].stack = 0
        game = make_game(monkeypatch, players=players)
        game.active_players_round = list(players)

        active = game._active_action_players()

        assert active == [players[0]]
