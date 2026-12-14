from src.classes.cards.card import Card
from src.classes.cards.suit import Suit
from src.classes.cards.value import Value

from tests.test_classes.test_new_game_step_based._helpers import make_game, make_players


class TestStrengthHelpers:
    def test_get_strength_snapshot_uses_component_estimators(self, monkeypatch):
        players = make_players(2)
        game = make_game(monkeypatch, players=players)
        observer = players[0]
        monkeypatch.setattr(game, "_estimate_preflop_strength", lambda player: 0.1)
        monkeypatch.setattr(game, "_estimate_made_hand_strength", lambda player: 0.2)
        monkeypatch.setattr(game, "_estimate_draw_potential", lambda player: 0.3)

        snapshot = game._get_strength_snapshot(observer)

        assert snapshot == {
            "preflop_strength": 0.1,
            "made_hand_strength": 0.0,
            "draw_potential": 0.3,
            "hand_strength": 0.1,
        }

    def test_estimate_preflop_strength_returns_zero_for_invalid_hole_cards(self, monkeypatch):
        players = make_players(1)
        game = make_game(monkeypatch, players=players)

        assert game._estimate_preflop_strength(players[0]) == 0.0

    def test_estimate_made_hand_strength_uses_best_hand_score(self, monkeypatch):
        players = make_players(1)
        game = make_game(monkeypatch, players=players)
        player = players[0]
        player.cards = [Card(None, Value.A, Suit.GREEN), Card(None, Value.K, Suit.BLACK)]
        game.cards_on_table = [
            Card(None, Value.Q, Suit.BLUE),
            Card(None, Value.J, Suit.RED),
            Card(None, Value.TEN, Suit.GREEN),
        ]
        monkeypatch.setattr("src.classes.new_game_step_based.evaluate_best_hand", lambda cards: (4, 12))

        assert game._estimate_made_hand_strength(player) == 0.5

    def test_estimate_draw_potential_is_positive_for_drawy_board(self, monkeypatch):
        players = make_players(1)
        game = make_game(monkeypatch, players=players)
        player = players[0]
        player.cards = [Card(None, Value.A, Suit.GREEN), Card(None, Value.K, Suit.GREEN)]
        game.cards_on_table = [
            Card(None, Value.Q, Suit.GREEN),
            Card(None, Value.J, Suit.GREEN),
            Card(None, Value.TEN, Suit.BLACK),
        ]

        assert game._estimate_draw_potential(player) > 0.0
