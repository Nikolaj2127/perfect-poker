from src.classes.game.game_status import GameStatus
from src.classes.game.gameState import GameState

from tests.test_classes.test_new_game_step_based._helpers import make_deck, make_game, make_players


class TestResetGame:
    def test_reset_game_sets_expected_defaults(self, monkeypatch):
        players = make_players(2, types=["player", "ai"])
        game = make_game(monkeypatch, players=players)
        deck = make_deck()

        game.reset_game(players=players, deck=deck)

        assert [player.name for player in game.players] == ["p1", "p2"]
        assert game.players is not players
        assert game.active_players_round == game.players
        assert game.active_players_game == game.players
        assert game.current_player is game.players[0]
        assert game.deck is deck
        assert game.pots == []
        assert game.to_call == 0
        assert game.cards_on_table == []
        assert game.state == GameState.PREFLOP
        assert game.dealer_index == -1
        assert game.big_blind_value == 20
        assert game.chips_on_table == 0
        assert game.last_showdown_display_info == []
        assert game.last_message == ""
        assert game.winners == []
        assert game.next_hand_time is None
        assert game.hand_active is True
        assert game.status == GameStatus.AWAITING_ACTION
        assert game.message == "Press New Hand to start."
        assert game.hand_number == 0
        assert game.reward == 0
        assert game.frame_iteration == 0
        assert game.round_complete is False