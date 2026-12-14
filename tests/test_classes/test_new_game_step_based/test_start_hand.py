from src.classes.cards.card import Card
from src.classes.cards.suit import Suit
from src.classes.cards.value import Value
from src.classes.player.player import Player

from tests.test_classes.test_new_game_step_based._helpers import make_game, make_players


def _stub_bet(self, bet, to_call, big_blind_value):
    needed = bet - (self.current_bet or 0)
    if needed <= 0:
        return 0
    amount = min(needed, self.stack)
    self.current_bet = (self.current_bet or 0) + amount
    self.stack -= amount
    return amount


class TestStartHand:
    def test_start_hand_initializes_new_hand_state(self, monkeypatch):
        monkeypatch.setattr(Player, "bet", _stub_bet)
        deck_cards = [Card(None, value, suit) for suit in Suit for value in Value]
        monkeypatch.setattr("src.classes.new_game_step_based.Deck.create_and_shuffle_deck", lambda self: list(deck_cards))

        players = make_players(2)
        game = make_game(monkeypatch, players=players)
        game.hand_number = 0
        game.dealer_index = -1

        game.start_hand()

        assert game.hand_number == 1
        assert game.cards_on_table == []
        assert game.pots == [[0, players]]
        assert game.to_call == 20
        assert len(players[0].cards) == 2
        assert len(players[1].cards) == 2
        assert players[0].current_bet == 10
        assert players[1].current_bet == 20
