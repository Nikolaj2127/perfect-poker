from src.classes.cards.card import Card
from src.classes.cards.suit import Suit
from src.classes.cards.value import Value
from src.classes.game.gameState import GameState

from tests.test_classes.test_new_game_step_based._helpers import make_deck, make_game


class TestDrawCards:
    def test_preflop_draw_cards_is_noop(self, monkeypatch):
        game = make_game(monkeypatch)
        game.deck = make_deck([Card(None, Value.A, Suit.GREEN)])
        game.cards_on_table = []
        game.state = GameState.PREFLOP

        game.draw_cards()

        assert game.cards_on_table == []

    def test_flop_draws_three_cards(self, monkeypatch):
        cards = [
            Card(None, Value.A, Suit.GREEN),
            Card(None, Value.K, Suit.BLACK),
            Card(None, Value.Q, Suit.BLUE),
            Card(None, Value.J, Suit.RED),
        ]
        game = make_game(monkeypatch)
        game.deck = make_deck(cards)
        game.cards_on_table = []
        game.state = GameState.FLOP

        game.draw_cards()

        assert len(game.cards_on_table) == 3
