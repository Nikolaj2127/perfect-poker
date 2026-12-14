from collections import deque
import copy
import io
import logging
import os
import random
from typing import List
import numpy as np
import pygame
import torch

from src.classes.cards.value import Value
from src.classes.game.game_status import GameStatus

from .game.gameState import GameState
from .cards.card import Card
from .player.player import Player
from .cards.deck import Deck
from .player.playerPostion import PlayerPostion
from src.ml_training.nn_helper import get_device
from .game.hand_evaluator import evaluate_best_hand, hand_rank_name

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

VALUE_ORDER = [Value.TWO, Value.THREE, Value.FOUR, Value.FIVE, Value.SIX, Value.SEVEN, Value.EIGHT, Value.NINE, Value.TEN, Value.J, Value.Q, Value.K, Value.A]

DEFAULT_PAYOUT_STRUCTURE = [1.0]  # Winner takes all by default, can be [0.70, 0.30] etc.

ACTION_SIZE = 11
BET_ACTIONS = {2, 3, 4, 5}
RAISE_ACTIONS = {6, 7, 8}
ALL_IN_ACTION = 9
FOLD_ACTION = 10

BET_PCT_BY_INDEX = {
    2: 0.33,
    3: 0.50,
    4: 0.66,
    5: 1.00,
}
RAISE_MULT_BY_INDEX = {
    6: 2,
    7: 3,
    8: 5,
}
HANDS_PER_MINUTE = 5
BB_RAISE_CONFIG = {
    1: 20,
    2: 30,
    3: 40,
    4: 60,
    5: 80,
    6: 100,
    7: 120,
    8: 150
}

class Game():
    def __init__(
        self,
        players: List[Player] | None = None,
        deck: Deck | None = None,
    ):
        # Ai opponent infos
        self.device = get_device()
        self.frozen_model = None # self._load_saved_frozen_model()
        self.last_ai_probs = None
        self.last_ai_logits = None
        self.last_ai_legal = None
        self.ai_hidden_states = {}

        self.reset_game(players, deck)
        self.start_hand()
    
    """Game initialization"""

    def reset_game(self, players=None, deck=None) -> None:
        ## Players
        self.players: List[Player] = list(players) if players else self._create_players()
        # The players participating in a game (Player is only removed after going broke)
        self.active_players_round: List[Player] = list(self.players)
        
        if hasattr(self, "opponent_manager") and self.opponent_manager is not None:
            self.opponent_manager.reset_hidden_states()
            self.opponent_manager.assign_profiles(self.players)
        # The players participating in a round (Player is removed when folded)
        self.active_players_game: List[Player] = list(self.players)
        self.current_player: Player = self.players[0]
        ## Board
        self.deck: Deck | None = deck
        self.pots: List = []
        self.to_call: int = 0
        self.cards_on_table: List[Card] = []
        self.state = GameState.PREFLOP
        self.dealer_index: int = -1
        self.big_blind_value: int = BB_RAISE_CONFIG[1]
        self.chips_on_table: int = 0
        ## Info
        self.last_showdown_display_info = []
        self.last_message: str = ""
        self.winners: List[Player] = []
        ## Misc.
        self.next_hand_time = None
        self.hand_active: bool = True
        self.status = GameStatus.AWAITING_ACTION
        self.message = "Press New Hand to start."
        self.hand_number = 0
        self.reward = 0
        self.frame_iteration = 0
        self.round_complete = False
        self._betting_opened = False
        self.blind_raise_index = 1

    def start_hand(self):
        """Initialize a new hand and return the next status."""
        # Update blinds every x hands
        if self.hand_number % HANDS_PER_MINUTE == 0 and self.blind_raise_index <= len(BB_RAISE_CONFIG):
            self.big_blind_value = BB_RAISE_CONFIG[self.blind_raise_index]
            self.blind_raise_index += 1
        self.hand_number += 1
        self.deck = Deck().create_and_shuffle_deck()
        self.cards_on_table = []
        self.pots = []
        self.chips_on_table = 0
        self.winners = []

        self.dealer_index += 1

        self.active_players_game = []
        self.active_players_round = []

        for player in self.players:
            if player.stack > 0:
                player.reset_flags()
                player.reset_hand_history()
                player.last_action_type = 0
                player.raises_this_hand = 0
                player.calls_this_hand = 0
                player.folds_this_hand = 0
                player.chips_committed_this_hand = 0
                player.current_bet = 0
                player.action_window = deque(maxlen=4)
                player.cards = []
                player.draw(self.deck)
                self.active_players_game.append(player)
                self.active_players_round.append(player)

        self.dealer_index = self.dealer_index % len(self.active_players_game)

        if len(self.active_players_game) < 2:
            self.hand_active = False
            self.last_message = "Need at least two players to start a hand."
            self.status = GameStatus.GAME_OVER
            return

        self.update_positions()
        self.post_blinds()
        # use a mutable list [amount, contributors] so amounts can be updated later
        self.pots.append([0, list(self.active_players_round)])

        self.state = GameState.PREFLOP

        self.to_call = self.big_blind_value
        
        # Calculate start-of-hand ICM
        icm_equities = self._compute_current_icm()
        self._hand_start_icm = icm_equities[0] if icm_equities else 0.0

        self._betting_in_progress = False
        # Preflop betting is already opened by blinds.
        self._betting_opened = True
        self.hand_active = True
        self._set_starting_player_for_state(self.state)
        self.last_message = "New hand started."

        logger.info(
            "Started new round with dealer_index=%d, current player=%s",
            self.dealer_index,
            self._player_label(self.current_player),
        )

        self.message = self.last_message or f"Hand {self.hand_number} started."
        if self.status == GameStatus.GAME_OVER:
            self.hand_active = False
            self.round_complete = True
        self.next_hand_time = None
        self.frame_iteration = 0

        self.status = GameStatus.AWAITING_ACTION
    
    def update_positions(self):
        """Assign Dealer/SmallBlind/BigBlind positions starting at `start_index` (dealer)."""
        
        n = len(self.active_players_game)

        for player in self.players:
            player.position = None

        if len(self.active_players_game) == 1:
            logger.info("Only one player left.")
            return

        if len(self.active_players_game) == 2:
            self.active_players_game[self.dealer_index].position = PlayerPostion.SB
            self.active_players_game[(self.dealer_index + 1) % n].position = PlayerPostion.BB
            self.current_player = self.active_players_game[self.dealer_index]
            return

        self.active_players_game[self.dealer_index].position = PlayerPostion.BTN
        self.active_players_game[(self.dealer_index + 1) % n].position = PlayerPostion.SB
        self.active_players_game[(self.dealer_index + 2) % n].position = PlayerPostion.BB
        
        if n == 3:
            self.current_player = self.active_players_game[self.dealer_index]
        else:
            self.active_players_game[(self.dealer_index + 3) % n].position = PlayerPostion.UTG
            self.current_player = self.active_players_game[(self.dealer_index + 3) % n]

    def post_blinds(self):
        
        heads_up = len(self.active_players_game) == 2

        for player in self.players:
            if player.position == PlayerPostion.SB or (heads_up and player.position == PlayerPostion.SB):
                blind = min(self.big_blind_value // 2, player.stack)
                self.bet(player, blind)

                logger.debug("Posted small blind of %d for %s", blind, player.name)
            elif player.position == PlayerPostion.BB:
                blind = min(self.big_blind_value, player.stack)
                self.bet(player, blind)
                
                logger.debug("Posted big blind of %d for %s", blind, self._player_label(player))

        logger.info(
            "Blinds posted: to_call=%d chips_on_table=%d",
            self.to_call,
            self.chips_on_table,
        )

    def _set_starting_player_for_state(self, state: GameState) -> None:
        if not self.active_players_round:
            self.current_player = None
            return

        heads_up = len(self.active_players_round) == 2
        if state == GameState.PREFLOP:
            start_after = PlayerPostion.BB
        else:
            start_after = PlayerPostion.BB if heads_up else PlayerPostion.BTN

        ordered = [p for p in self.players if p in self.active_players_round and not p.has_folded]
        start_index = next((i for i, p in enumerate(ordered) if p.position == start_after), None)
        if start_index is None:
            for candidate in ordered:
                if not candidate.has_folded and not candidate.is_all_in:
                    self.current_player = candidate
                    return
            self.current_player = None
            return

        for offset in range(1, len(ordered) + 1):
            candidate = ordered[(start_index + offset) % len(ordered)]
            if not candidate.has_folded and not candidate.is_all_in:
                self.current_player = candidate
                return
                
        self.current_player = None
    """Turn logic"""

    def play_step(self, action, action_idx=None, draw_table=None, tick=None, auto_start_next_hand=True):
        if draw_table and tick:
            for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        quit()
        
        if action_idx is not None:
            agent = self.players[0]
            pre_bet = getattr(agent, "current_bet", 0)
            pre_to_call = getattr(self, "to_call", 0)
            try:
                strength_snapshot = self._get_strength_snapshot(agent)
            except Exception:
                strength_snapshot = None
        else:
            pre_bet = pre_to_call = 0
            strength_snapshot = None

        self.step(action)

        if self.status == GameStatus.ILLEGAL_MOVE:
            # Penalty for illegal moves so the agent learns to avoid them
            return True, -0.5, self.status
            
        self.opponent_turns_until_player(draw_table, tick)

        step_reward = 0.0

        
        # stop only on actual terminal game states
        if self.status == GameStatus.GAME_OVER or self.status == GameStatus.GAME_WON:
            reached_showdown = len(self.cards_on_table) >= 3
            step_reward += float(self._compute_terminal_reward(self.winners or [], reached_showdown, self.status))
            self.reward = step_reward
            return True, step_reward, self.status
        
        finished_status = None

        if draw_table and tick:
            # schedule the next hand when a hand finishes (but don't if the whole game ended)
            if auto_start_next_hand and not self.hand_active and (self.status == GameStatus.HAND_WON or self.status == GameStatus.HAND_LOST) and self.next_hand_time is None:
                # if winners were determined via showdown path, treat as showdown reached; otherwise maybe uncontested
                # simple heuristic: if any board cards exist at river or winners contains >0 from showdown
                reached_showdown = len(self.cards_on_table) >= 3
                step_reward += float(self._compute_terminal_reward(self.winners or [], reached_showdown, self.status))
                self.reward = step_reward

                finished_status = self.status
                self.next_hand_time = pygame.time.get_ticks() + 0
            
            # if a next-hand is scheduled and the delay elapsed, start it
            if auto_start_next_hand and self.next_hand_time is not None and pygame.time.get_ticks() >= self.next_hand_time:
                self.next_hand_time = None
                self.start_hand()

            draw_table()
            tick(60)
        else:
            reached_showdown = False
            if auto_start_next_hand and not self.hand_active and (self.status in (GameStatus.HAND_WON, GameStatus.HAND_LOST)):
                # if winners were determined via showdown path, treat as showdown reached; otherwise maybe uncontested
                # simple heuristic: if any board cards exist at river or winners contains >0 from showdown
                reached_showdown = len(self.cards_on_table) >= 3
                step_reward += float(self._compute_terminal_reward(self.winners or [], reached_showdown, self.status))
                self.reward = step_reward

                finished_status = self.status
                self.start_hand()
        
        if finished_status is not None:
            return False, step_reward, finished_status

        self.reward = step_reward
        return False, step_reward, self.status
    
    def step(self, action: tuple[int, int]):
        """Apply a single action for the current player and advance state."""
        self.frame_iteration += 1

        if not self.hand_active:
            logger.error("Hand not active")
            return

        if self.current_player is None:
            self.status = GameStatus.AWAITING_ACTION
            return
        
        if self.current_player.type == "random" or self.current_player.type == "ai":
            if hasattr(self, "opponent_manager") and self.opponent_manager is not None:
                action = self.opponent_manager.get_action(self, self.current_player)
            else:
                action = self.random_opponent()

        action_result = self.evaluate_action(action)

        if self.status == GameStatus.ILLEGAL_MOVE:
            print(f"Illegal Move, {self.current_player.type}. Action: {action}, Stack: {self.current_player.stack}, To_Call: {self.to_call}, Bet: {self.current_player.current_bet}")
            if self.current_player.stack <= 0:
                print(f"CRITICAL BUG: Player {self.current_player.name} has stack {self.current_player.stack}, is_all_in={self.current_player.is_all_in}, has_folded={self.current_player.has_folded}")
                print(f"Active players: {[p.name for p in self.active_players_round]}")
                import traceback
                traceback.print_stack()
            return
        
        if action_result == "awaiting_action":
            self.status = GameStatus.AWAITING_ACTION
            return

        live_players = [p for p in self.active_players_round if not p.has_folded]
        if len(live_players) == 1:
            winner = live_players[0]
            pot_amount = sum(p.current_bet or 0 for p in self.active_players_round)
            winner.stack += pot_amount
            self.winners = [winner]
            self.hand_active = False
            # Check if last message is redundant
            self.last_message = f"{winner.name} wins uncontested and takes {pot_amount} chips."
            self.message = self.last_message
            self._finalize_hand()
            return

        self._advance_turn()

        if self._betting_round_complete():
            return self._advance_street_or_showdown()

        self.status = GameStatus.AWAITING_ACTION
        return
    
    def evaluate_action(self, action):
        if action is None:
            # ML mode can pause here and resume once the environment provides an action.
            logger.debug("Betting turn paused awaiting action from %s", self._player_label(self.current_player))
            return "awaiting_action"
        
        if self.current_player.stack <= 0 or self.current_player.has_folded:
            self.status = GameStatus.ILLEGAL_MOVE
            return
        
        action_idx = int(action[0])

        match action_idx:
            # Check
            case 0:
                if self.current_player.current_bet == self.to_call:
                    self.current_player.had_turn = True
                else:
                    self.status = GameStatus.ILLEGAL_MOVE
                    return

            # Call
            case 1:
                if self.current_player.current_bet < self.to_call:
                    self.current_player.call(self.to_call)
                    self.to_call = max(self.to_call, self.current_player.current_bet or 0)
                    self.current_player.had_turn = True

                    logger.debug(
                        "%s called for %d; to_call=%d chips_on_table=%d",
                        self._player_label(self.current_player),
                        self.to_call or 0,
                        self.chips_on_table,
                    )
                else:
                    self.status = GameStatus.ILLEGAL_MOVE
                    return
            
            # Bet sizes (only before a bet has opened)
            case 2 | 3 | 4 | 5:
                if self._betting_opened:
                    self.status = GameStatus.ILLEGAL_MOVE
                    return

                amount = int(action[1] or 0)
                if amount <= 0:
                    amount = self._action_amount_for_index(action_idx, self.current_player)

                if amount > 0:
                    contributed = self.current_player.bet(amount, self.to_call, self.big_blind_value)
                    if contributed <= 0:
                        self.status = GameStatus.ILLEGAL_MOVE
                        return
                    self.chips_on_table += contributed
                    self.to_call = max(self.to_call, self.current_player.current_bet or 0)
                    self.current_player.had_turn = True
                    self._betting_opened = True

                    logger.debug(
                        "%s bet to %d; to_call=%d chips_on_table=%d",
                        self._player_label(self.current_player),
                        amount,
                        self.to_call or 0,
                        self.chips_on_table,
                    )
                else:
                    self.status = GameStatus.ILLEGAL_MOVE
                    return

            # Raise sizes (only after a bet has opened)
            case 6 | 7 | 8:
                if not self._betting_opened:
                    self.status = GameStatus.ILLEGAL_MOVE
                    return

                amount = int(action[1] or 0)
                if amount <= 0:
                    amount = self._action_amount_for_index(action_idx, self.current_player)

                if amount > 0:
                    contributed = self.current_player.bet(amount, self.to_call, self.big_blind_value)
                    if contributed <= 0:
                        self.status = GameStatus.ILLEGAL_MOVE
                        return
                    self.chips_on_table += contributed
                    self.to_call = max(self.to_call, self.current_player.current_bet or 0)
                    self.current_player.had_turn = True
                    self._betting_opened = True

                    logger.debug(
                        "%s raised to %d; to_call=%d chips_on_table=%d",
                        self._player_label(self.current_player),
                        amount,
                        self.to_call or 0,
                        self.chips_on_table,
                    )
                else:
                    self.status = GameStatus.ILLEGAL_MOVE
                    return

            # All-in
            case 9:
                amount = int(action[1] or 0)
                if amount <= 0:
                    amount = self._action_amount_for_index(action_idx, self.current_player)

                if amount > 0:
                    contributed = self.current_player.bet(amount, self.to_call, self.big_blind_value)
                    if contributed <= 0:
                        self.status = GameStatus.ILLEGAL_MOVE
                        return
                    self.chips_on_table += contributed
                    self.to_call = max(self.to_call, self.current_player.current_bet or 0)
                    self.current_player.had_turn = True
                    self._betting_opened = True
                else:
                    self.status = GameStatus.ILLEGAL_MOVE
                    return

            # Fold
            case 10:
                self.current_player.fold()
                logger.debug("%s folded", self._player_label(self.current_player))
                self.current_player.had_turn = True
            
            case _:
                logger.warning("Unknown action code %s from %s", action[0], self._player_label(self.current_player))
        
        self.current_player.record_action(
            int(self.state),
            int(action_idx),
            int(action[1]),
            self.to_call
        )
        
    def _advance_turn(self) -> None:
        active = self._active_action_players()
        if not active:
            self.current_player = None
            return

        if self.current_player not in active:
            self.current_player = active[0]
            return

        current_index = self.players.index(self.current_player)
        for offset in range(1, len(self.players) + 1):
            candidate = self.players[(current_index + offset) % len(self.players)]
            if candidate in active:
                self.current_player = candidate
                return

        self.current_player = active[0]
    
    def _active_action_players(self) -> List[Player]:
        return [
            player
            for player in self.active_players_round
            if not player.has_folded and not player.is_all_in and player.stack > 0
        ]
    
    def _advance_street_or_showdown(self) -> str:
        for player in self.active_players_round:
            player.had_turn = False

        if self.state == GameState.RIVER or all(p.is_all_in or p.has_folded for p in self.active_players_round):
            while self.state != GameState.RIVER:
                self.state = GameState(self.state + 1)
                self.draw_cards()
                
            self.build_side_pots()
            self.winners = self.showdown()
            self.hand_active = False
            self.round_complete = True
            if self.winners:
                self.last_message = "Showdown winners: " + ", ".join(p.name for p in self.winners)
            return self._finalize_hand()

        self.state = GameState(self.state + 1)

        self._betting_opened = False

        self.draw_cards()
        self._set_starting_player_for_state(self.state)
        self.last_message = f"Advanced to {self.state.name.lower()}"
        self.status = GameStatus.STREET_ADVANCED
        return
    
    def _finalize_hand(self) -> str:
        self.active_players_game = [p for p in self.players if p.stack > 0]
        if self.players[0].stack <= 0:
            self.status = GameStatus.GAME_OVER
            return
        if len(self.active_players_game) <= 1:
            if self.active_players_game[0] == self.players[0]:
                self.status = GameStatus.GAME_WON
                return
            else:
                self.status = GameStatus.GAME_OVER
                return
        elif self.players[0] in self.winners:
            self.status = GameStatus.HAND_WON
            return
        self.status = GameStatus.HAND_LOST
        return

    """Opponent logic"""

    def opponent_turns_until_player(self, draw_table=None, tick=None):
        # let AI act until a human's turn
        while self.hand_active and self.current_player is not None and self.current_player.type != "player":
            if draw_table is not None:
                pygame.time.delay(200)
            self.step(None)
            if self.status == GameStatus.ILLEGAL_MOVE:
                offender = self.current_player
                if offender is None:
                    break

                # Illegal AI action: treat as a fold and advance to prevent infinite loops.
                offender.fold()
                offender.had_turn = True
                self.status = GameStatus.AWAITING_ACTION

                live_players = [p for p in self.active_players_round if not p.has_folded]
                if len(live_players) == 1:
                    winner = live_players[0]
                    pot_amount = sum(p.current_bet or 0 for p in self.active_players_round)
                    winner.stack += pot_amount
                    self.winners = [winner]
                    self.hand_active = False
                    self.last_message = f"{winner.name} wins uncontested and takes {pot_amount} chips."
                    self.message = self.last_message
                    self._finalize_hand()
                    break

                self._advance_turn()
                if self._betting_round_complete():
                    self._advance_street_or_showdown()
            if draw_table is not None:
                draw_table()
            if tick is not None:
                tick(60)

    def random_opponent(self):
        player = self.current_player
        if player is None:
            return (0, 0)

        from src.ml_training.env import PokerEnv
        _, legal = PokerEnv.extract_state(self, player)
        legal_idxs = [i for i, v in enumerate(legal) if v]
        if not legal_idxs:
            return (0, 0)
        action_idx = int(random.choice(legal_idxs))
        return self._action_tuple_from_index(action_idx, player)




    """Hand evaluation / Game end"""
    
    def showdown(self):
        scores = []
        eligible_for_showdown = [player for player in self.active_players_round if not player.has_folded]
        for player in eligible_for_showdown:
            all_cards = player.cards + self.cards_on_table
            score = evaluate_best_hand(all_cards)
            scores.append((player, score))

        logger.info(
            "Showdown started with %d active player(s) and pot=%d",
            len(scores),
            sum(p[0] for p in self.pots),
        )

        if not scores:
            logger.warning("Showdown called without eligible players")
            return []
        
        overall_winners = []

        for pot in self.pots:
            pot_players = pot[1]
            eligible_scores = [score for score in scores if score[0] in pot_players]
            if not eligible_scores:
                continue

            best_score = max(score_value for _, score_value in eligible_scores)
            winners = [player for player, score_value in eligible_scores if score_value == best_score]
            overall_winners.extend(winners)

            pot_amount = pot[0]
            if pot_amount > 0 and winners:
                share = pot_amount // len(winners)
                remainder = pot_amount % len(winners)
                for index, winner in enumerate(winners):
                    winner.stack += share
                    if index == 0:
                        winner.stack += remainder

            logger.info(
                "Showdown resolved pot=%d winners=%s",
                pot_amount,
                ", ".join(player.name for player in winners),
            )

        self.pots = []

        unique_winners = []
        for player in overall_winners:
            if player not in unique_winners:
                unique_winners.append(player)

        # prepare display info for UI: mark any unique_winners as winners
        winners_set = set(unique_winners)
        display = []
        for player, score in scores:
            hand_name = hand_rank_name(score) if score is not None else ""
            display.append((player.name, hand_name, player in winners_set))
        self.last_showdown_display_info = display

        logger.info(
            "Showdown complete; winners=%s",
            ", ".join(player.name for player in unique_winners),
        )

        return unique_winners
    
    """Helper functions"""

    def _player_label(self, player: Player) -> str:
        if player is None:
            return "<none>"
        return getattr(player, "name", str(player))

    def _card_label(self, card: Card) -> str:
        if card is None:
            return "<none>"
        value = getattr(card.value, "name", str(card.value))
        suit = getattr(card.suit, "name", str(card.suit))
        return f"{value}{suit}"
    
    def _betting_round_complete(self) -> bool:
        active = self._active_action_players()
        if not active:
            return True
        for p in active:
            logger.info(p.name, p.had_turn, p.current_bet, self.to_call, p.stack, self.state)
        return all(p.had_turn and p.current_bet == self.to_call for p in active)
    
    def bet(self, player: Player, bet_amount: int):
        if bet_amount < 0:
            logger.info("Invalid bet amount.")
            return
        player.bet(bet_amount, self.to_call, self.big_blind_value)
        self.to_call = max(self.to_call, player.current_bet or 0)
    
    def draw_cards(self):
        # draw based on current self.state (GameState enum)
        if self.state == GameState.PREFLOP:
            return
        elif self.state == GameState.FLOP:
            for _ in range(3):
                card = self.deck.pop()
                self.cards_on_table.append(card)
                logger.debug("Dealt flop card: %s", self._card_label(card))
        elif self.state in (GameState.TURN, GameState.RIVER):
            card = self.deck.pop()
            self.cards_on_table.append(card)
            logger.debug("Dealt %s card: %s", self.state.name.lower(), self._card_label(card))
    
    def build_side_pots(self):
        eligible_players = [
            player
            for player in self.active_players_round
            if not player.has_folded and (player.current_bet or 0) > 0
        ]

        if not eligible_players:
            self.pots = []
            return

        all_in_thresholds = sorted(
            {
                int(player.current_bet)
                for player in eligible_players
                if player.is_all_in and (player.current_bet or 0) > 0
            }
        )

        if not all_in_thresholds:
            self.pots = [[int(sum(int(player.current_bet or 0) for player in eligible_players)), list(eligible_players)]]
            for player in eligible_players:
                player.current_bet = 0
            return

        remaining_bets = {player: int(player.current_bet or 0) for player in eligible_players}
        new_pots = []
        previous_threshold = 0

        for threshold in all_in_thresholds:
            tier = int(threshold - previous_threshold)
            if tier <= 0:
                previous_threshold = threshold
                continue

            pot_amount = 0
            contributors = []
            for player in eligible_players:
                contribution = min(remaining_bets[player], tier)
                if contribution > 0:
                    pot_amount += contribution
                    remaining_bets[player] -= contribution
                    contributors.append(player)

            if pot_amount > 0 and contributors:
                new_pots.append([pot_amount, contributors])

            previous_threshold = threshold

        tail_contributors = [player for player in eligible_players if remaining_bets[player] > 0]
        if tail_contributors:
            tail_amount = int(sum(remaining_bets[player] for player in tail_contributors))
            if tail_amount > 0:
                new_pots.append([tail_amount, tail_contributors])

        self.pots = new_pots
        for player in eligible_players:
            player.current_bet = 0
    
    def _create_players(self) -> List[Player]:
        return [
            Player("p1", 500, type="player"),
            Player("p2", 500, type="ai"),
            Player("p3", 500, type="ai"),
        ]

    """Helper functions for ml_learning"""
    
    def _get_strength_snapshot(self, observer: Player) -> dict:
        """Return the current strength signals used by observations and reporting."""
        hole_cards = list(observer.cards or [])
        board_cards = list(self.cards_on_table or [])
        valid_cards = [c for c in hole_cards + board_cards if c is not None and c.value is not None and c.suit is not None]

        preflop_strength = float(self._estimate_preflop_strength(observer))
        made_hand_strength = float(self._estimate_made_hand_strength(observer)) if len(valid_cards) >= 5 else 0.0
        draw_potential = float(self._estimate_draw_potential(observer))
        hand_strength = made_hand_strength if len(valid_cards) >= 5 else preflop_strength

        return {
            "preflop_strength": preflop_strength,
            "made_hand_strength": made_hand_strength,
            "draw_potential": draw_potential,
            "hand_strength": hand_strength,
        }
    
    def _estimate_preflop_strength(self, observer: Player) -> float:
        """Return a compact 0-1 strength estimate for the hole cards before the flop."""
        hole_cards = list(observer.cards or [])
        board_cards = list(self.cards_on_table or [])
        all_cards = [card for card in hole_cards + board_cards if card is not None and card.value is not None and card.suit is not None]

        if len(hole_cards) < 2 or any(card is None or card.value is None or card.suit is None for card in hole_cards):
            logging.error("Invalid hole cards.")
            return 0.0

        if len(all_cards) >= 5:
            return self._estimate_made_hand_strength(observer)

        ranks = sorted((VALUE_ORDER.index(card.value) + 2 for card in hole_cards), reverse=True)
        suited = 1.0 if hole_cards[0].suit == hole_cards[1].suit else 0.0
        pair = 1.0 if ranks[0] == ranks[1] else 0.0
        gap = abs(ranks[0] - ranks[1])

        high_card_component = ((ranks[0] + ranks[1]) / 28.0)
        pair_component = 0.45 if pair else 0.0
        suited_component = 0.08 * suited
        connectivity_component = max(0.0, 0.1 - (gap * 0.02))

        strength = high_card_component * 0.45 + pair_component + suited_component + connectivity_component
        return float(np.clip(strength, 0.0, 1.0))

    def _estimate_made_hand_strength(self, observer: Player) -> float:
        """Return a compact 0-1 strength estimate for the current made hand."""
        hole_cards = list(observer.cards or [])
        board_cards = list(self.cards_on_table or [])
        all_cards = [card for card in hole_cards + board_cards if card is not None and card.value is not None and card.suit is not None]

        if len(all_cards) < 5:
            logging.error("Invalid board cards.")
            return 0.0

        try:
            score = evaluate_best_hand(all_cards)
            return float(score[0]) / 8.0
        except Exception:
            logging.error("Error evaluating hand.")
            return 0.0

    def _estimate_draw_potential(self, observer: Player) -> float:
        """Estimate flush/straight draw potential 0-1 based on hole+board (postflop mainly)."""
        hole_cards = list(observer.cards or [])
        board_cards = list(self.cards_on_table or [])
        all_cards = [card for card in hole_cards + board_cards if card is not None and card.value is not None and card.suit is not None]

        # Flush draw: count suits
        suit_counts = {}
        for c in all_cards:
            key = getattr(c.suit, "name", str(c.suit))
            suit_counts[key] = suit_counts.get(key, 0) + 1

        flush_draw_score = 0.0
        for cnt in suit_counts.values():
            if cnt >= 5:
                flush_draw_score = 1.0
                break
            if cnt == 4:
                flush_draw_score = max(flush_draw_score, 0.9)
            if cnt == 3:
                flush_draw_score = max(flush_draw_score, 0.3)

        # Straight draw: look for runs of 4 in ranks
        ranks = sorted({(VALUE_ORDER.index(c.value) + 2) for c in all_cards}, reverse=True)
        if 14 in ranks:
            ranks.append(1)

        run = 1
        max_run = 1
        for i in range(1, len(ranks)):
            if ranks[i-1] - 1 == ranks[i]:
                run += 1
                max_run = max(max_run, run)
            elif ranks[i-1] != ranks[i]:
                run = 1

        straight_draw_score = 0.0
        if max_run >= 5:
            straight_draw_score = 1.0
        elif max_run == 4:
            straight_draw_score = 0.9
        elif max_run == 3:
            straight_draw_score = 0.35

        draw_strength = float(np.clip(0.6 * flush_draw_score + 0.4 * straight_draw_score, 0.0, 1.0))
        return draw_strength

    def _compute_current_icm(self) -> list[float]:
        """Helper to get current ICM equities for all players based on their stacks."""
        if not self.players:
            return []
            
        from src.ml_training.icm import calculate_icm
        stacks = [float(p.stack) for p in self.players]
        
        # Use configurable payout structure or default to winner-takes-all
        payouts = getattr(self, "payout_structure", DEFAULT_PAYOUT_STRUCTURE)
        
        return calculate_icm(stacks, payouts)

    def _compute_terminal_reward(self, winners: list[Player], reached_showdown: bool, status: GameStatus = None) -> float:
        """Terminal reward based purely on ICM equity delta."""
        if not self.players:
            return 0.0
        
        # Calculate ending ICM equity
        end_icm_equities = self._compute_current_icm()
        end_icm = end_icm_equities[0] if end_icm_equities else 0.0
        
        start_icm = float(getattr(self, "_hand_start_icm", end_icm))
        
        # The reward is strictly the change in expected tournament equity
        icm_delta = end_icm - start_icm
        
        # We can optionally scale it to a convenient range so learning is stable. 
        # ICM equities are 0.0 to 1.0. If stack is e.g. 500, then Delta is small.
        # We multiply by 10 to get a percentage of the total prize pool, but keep it small.
        reward = icm_delta * 10.0
        
        # Add a large discrete reward for tournament survival/win to incentivize long-term play
        if status == GameStatus.GAME_WON:
            reward += 1.0
        elif status == GameStatus.GAME_OVER:
            reward -= 1.0
            
        clip_max = 2.0
        reward = float(np.clip(reward, -clip_max, clip_max))
        return reward
    
    """Helper function for playing against model"""

    def set_frozen_model(self, model):
        pass

    def sync_frozen_model(self, model):
        if hasattr(self, "opponent_manager") and self.opponent_manager is not None:
            self.opponent_manager.sync_recent_model(model)

    def _action_amount_for_index(self, action_idx: int, player: Player) -> int:
        pot_total = int(sum(p.current_bet or 0 for p in self.players))
        min_inc = max(1, int(self.big_blind_value or 1))

        if action_idx in BET_PCT_BY_INDEX:
            pct = float(BET_PCT_BY_INDEX[action_idx])
            bet_size = int(round(pot_total * pct))
            bet_size = max(bet_size, min_inc)
            return int((player.current_bet or 0) + bet_size)

        if action_idx in RAISE_MULT_BY_INDEX:
            base = max(int(self.to_call or 0), int(player.current_bet or 0))
            mult = int(RAISE_MULT_BY_INDEX[action_idx])
            return int(max(base * mult, base + min_inc))

        if action_idx == ALL_IN_ACTION:
            return int((player.current_bet or 0) + (player.stack or 0))

        return 0

    def _action_tuple_from_index(self, action_idx: int, player: Player) -> tuple[int, int]:
        amount = 0
        if action_idx in BET_ACTIONS or action_idx in RAISE_ACTIONS or action_idx == ALL_IN_ACTION:
            amount = self._action_amount_for_index(action_idx, player)
        return (int(action_idx), int(amount))