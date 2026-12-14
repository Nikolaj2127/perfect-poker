from tests.test_classes.test_new_game_step_based._helpers import make_game, make_players


class TestBuildSidePots:
    def test_no_all_in_players_is_noop(self, monkeypatch):
        players = make_players(2)
        players[0].current_bet = 80
        players[1].current_bet = 80
        game = make_game(monkeypatch, players=players)
        game.active_players_round = list(players)

        game.build_side_pots()

        assert len(game.pots) == 1
        assert game.pots[0][0] == 160
        assert game.pots[0][1] == [players[0], players[1]]

    def test_builds_tiered_side_pots_for_all_in_players(self, monkeypatch):
        players = make_players(3)
        players[0].current_bet = 50
        players[0].is_all_in = True
        players[1].current_bet = 100
        players[1].is_all_in = True
        players[2].current_bet = 150
        game = make_game(monkeypatch, players=players)
        game.active_players_round = list(players)

        game.build_side_pots()

        assert len(game.pots) == 3
        assert game.pots[0][0] == 150
        assert game.pots[1][0] == 100
        assert game.pots[2][0] == 50
