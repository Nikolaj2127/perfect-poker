from typing import List
import random
from .card import Card
from .suit import Suit
from .value import Value

class Deck():
    def __init__(self):
        self.cards = []
    
    def create_deck(self):
        self.cards = []
        for s in Suit:
            for v in Value:
                self.cards.append(Card(None, v, s))
    
    def shuffle_deck(self):
        random.shuffle(self.cards)
    
    def create_and_shuffle_deck(self):
        self.create_deck()
        self.shuffle_deck()
        return self.cards
    
    def pop(self):
        return self.cards.pop()