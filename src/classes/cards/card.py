from .suit import Suit
from .value import Value


class Card:
    """A playing card: a value and a suit."""

    def __init__(self, name: str, value: Value, suit: Suit):
        self.name = name
        self.value = value
        self.suit = suit

    def print_card(self):
        # Face cards are named by letter; number cards print their value
        if self.value.name in ("J", "Q", "K", "A"):
            print(f"{self.value.name}, {self.suit.name}")
        else:
            print(f"{self.value}, {self.suit.name}")
