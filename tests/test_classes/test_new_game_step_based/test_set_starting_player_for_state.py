from src.classes.game.gameState import GameState
from src.classes.player.playerPostion import PlayerPostion

from tests.test_classes.test_new_game_step_based._helpers import make_game, make_players


class TestSetStartingPlayerForState:
    def test_preflop_starts_after_big_blind(self, monkeypatch):
        players = make_players(3)
        game = make_game(monkeypatch, players=players)
        game.active_players_round = list(players)
        game.players = list(players)
        players[0].position = PlayerPostion.BTN
        players[1].position = PlayerPostion.SB
        players[2].position = PlayerPostion.BB

        game._set_starting_player_for_state(GameState.PREFLOP)

        assert game.current_player == players[0]

    def test_flop_heads_up_starts_after_big_blind(self, monkeypatch):
        players = make_players(2)
        game = make_game(monkeypatch, players=players)
        game.active_players_round = list(players)
        game.players = list(players)
        players[0].position = PlayerPostion.SB
        players[1].position = PlayerPostion.BB

        game._set_starting_player_for_state(GameState.FLOP)

        assert game.current_player == players[0]

    def test_no_active_players_clears_current_player(self, monkeypatch):
        game = make_game(monkeypatch)
        game.active_players_round = []

        game._set_starting_player_for_state(GameState.PREFLOP)

        assert game.current_player is None
