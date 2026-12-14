from src.classes.player.playerPostion import PlayerPostion

from tests.test_classes.test_new_game_step_based._helpers import make_game, make_players


class TestUpdatePositions:
    def test_update_positions_for_two_players(self, monkeypatch):
        players = make_players(2, types=["player", "ai"])
        game = make_game(monkeypatch, players=players)
        game.dealer_index = 0

        game.update_positions()

        assert players[0].position == PlayerPostion.SB
        assert players[1].position == PlayerPostion.BB
        assert game.current_player == players[0]

    def test_update_positions_for_three_players(self, monkeypatch):
        players = make_players(3)
        game = make_game(monkeypatch, players=players)
        game.dealer_index = 0

        game.update_positions()

        # Three-handed there is no UTG: the button acts first preflop.
        assert players[0].position == PlayerPostion.BTN
        assert players[1].position == PlayerPostion.SB
        assert players[2].position == PlayerPostion.BB
        assert game.current_player == players[0]

    def test_update_positions_for_four_players_new_dealer_index(self, monkeypatch):
        players = make_players(4)
        game = make_game(monkeypatch, players=players)
        game.dealer_index = 1

        game.update_positions()

        assert players[0].position == PlayerPostion.UTG
        assert players[1].position == PlayerPostion.BTN
        assert players[2].position == PlayerPostion.SB
        assert players[3].position == PlayerPostion.BB
        assert game.current_player == players[0]
