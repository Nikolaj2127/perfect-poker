from src.classes.cards.card import Card
from src.classes.cards.deck import Deck
from src.classes.cards.suit import Suit
from src.classes.cards.value import Value
from src.classes.new_game_step_based import Game
from src.classes.player.player import Player


def make_players(count=3, types=None, stacks=None):
    players = []
    for index in range(count):
        player_type = types[index] if types and index < len(types) else ("player" if index == 0 else "ai")
        stack = stacks[index] if stacks and index < len(stacks) else 500
        players.append(Player(f"p{index + 1}", stack=stack, is_ai=player_type != "player", type=player_type))
    return players


def make_game(monkeypatch, players=None):
    original_start_hand = Game.start_hand
    monkeypatch.setattr(Game, "start_hand", lambda self: None)
    game = Game(players=players or make_players())
    monkeypatch.setattr(Game, "start_hand", original_start_hand)
    return game


def make_deck(cards=None):
    deck = Deck()
    if cards is None:
        cards = [Card("", value, suit) for suit in Suit for value in Value]
    deck.cards = list(cards)
    return deck
