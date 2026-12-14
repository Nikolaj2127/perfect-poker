from collections import deque
from typing import List
from ..cards.card import Card
from .playerPostion import PlayerPostion


class Player():
    def __init__(self, name: str, stack: int = 500, is_ai: bool = False, position: PlayerPostion = None, type: str = "player"):
        # Support both the current keyword style and the legacy positional form used by tests.
        self.name: str = name
        self.cards: List[Card] = []
        self.stack: int = stack
        self.current_bet: int = 0
        self.position: PlayerPostion = position
        self.has_folded: bool = False
        self.is_all_in: bool = False
        self.had_turn: bool = False
        self.action: tuple[int, int] = None
        self.action_history: List[tuple[int, int, int]] = []
        self.action_window = deque(maxlen=4)
        self.last_action_type = 0
        self.raises_this_hand = 0
        self.calls_this_hand = 0
        self.folds_this_hand = 0
        self.chips_committed_this_hand = 0
        self.is_ai: bool = is_ai
        self.type: str = type # player, random, model
    
    def draw(self, deck):
        if self.cards is None:
            self.cards = []
        self.cards.append(deck.pop())
        self.cards.append(deck.pop())
    

    def bet(self, bet, to_call, big_blind_value):
        """Place a bet to set this player's `current_bet` to `bet` (absolute).

        Parameters:
        - bet: target absolute bet (player's current_bet will become this)
        - to_call: current highest absolute bet at table
        - big_blind_value: minimum raise amount

        Returns the amount of chips contributed by this action (0 means invalid/no-op).
        """
        if self.stack <= 0:
            # no chips to bet
            return 0

        # If player is trying to match the current to_call, treat as a call
        if bet == to_call:
            return self.call(to_call)

        # amount the player needs to put in now (absolute bet minus current contribution)
        needed = bet - self.current_bet
        if needed <= 0:
            return 0

        # allow an all-in even if it's below the min_bet
        if needed >= self.stack:
            amount = self.stack
            self.current_bet = self.current_bet + amount
            self.stack = 0
            self.is_all_in = True
            return amount

        # If this is a raise (bet > to_call), require a valid increment.
        if bet > to_call:
            min_increment = big_blind_value
            # If player had no prior contribution, the raise is measured over to_call.
            if self.current_bet == 0:
                if bet - to_call < min_increment:
                    return 0
            else:
                if needed < min_increment:
                    return 0

        # If bet is below the current to_call and not all-in, reject
        if bet < to_call:
            return 0

        # normal raise
        self.stack -= needed
        self.current_bet = self.current_bet + needed
        return needed
    
    def call(self, to_call):
        """Call the current `to_call` (absolute). Returns chips contributed by this call."""
        needed = (to_call or 0) - (self.current_bet or 0)
        if needed <= 0:
            # nothing to put in
            return 0

        if needed >= self.stack:
            amount = self.stack
            self.current_bet = (self.current_bet or 0) + amount
            self.stack = 0
            self.is_all_in = True
            return amount

        self.stack -= needed
        self.current_bet = (self.current_bet or 0) + needed
        return needed

    
    def fold(self):
        self.has_folded = True
        return

    def reset_flags(self):
        self.has_folded = False
        self.is_all_in = False
        self.had_turn = False

    def reset_hand_history(self):
        self.action_history = []

    def record_action(self, street: int, action_type: int, amount: int, to_call: int):
        self.last_action_type = int(action_type)
        self.chips_committed_this_hand += int(amount or 0)

        if action_type in (2, 3, 4, 5, 6, 7, 8, 9):
            self.raises_this_hand += 1
        elif action_type == 1:
            self.calls_this_hand += 1
        elif action_type == 10:
            self.folds_this_hand += 1
        
        self.action_history.append((int(street), int(action_type), int(amount or 0), int(to_call or 0)))

    def __str__(self):
        position = getattr(self.position, "name", None)
        if position:
            return f"{self.name}({position})"
        return self.name

    def __repr__(self):
        return self.__str__()