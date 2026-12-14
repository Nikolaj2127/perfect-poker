import logging
from typing import Tuple, Dict, Any, Optional

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from src.classes.cards.card import Card
from src.classes.new_game_step_based import Game

logger = logging.getLogger(__name__)

# Action space constants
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

class PokerEnv(gym.Env):
    """
    Standardized Gymnasium environment for the PerfectPoker game.
    """
    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, render_mode: Optional[str] = None):
        super().__init__()
        self.render_mode = render_mode
        self.game = Game()
        
        # Attach OpponentManager for AI turns
        from src.ml_training.opponents import OpponentManager
        # Force CPU for opponent models in environments to prevent CUDA context locks in multiprocessing
        self.game.opponent_manager = OpponentManager(device="cpu")
        self.game.opponent_manager.assign_profiles(self.game.players)
        
        # Action space: 11 discrete actions
        # 0: Check, 1: Call, 2-5: Bets, 6-8: Raises, 9: All-in, 10: Fold
        self.action_space = spaces.Discrete(ACTION_SIZE)
        
        # Observation space: Dictionary containing state vector and action mask
        # We use a Dict space so RL libraries can natively handle invalid action masking.
        self.observation_space = spaces.Dict({
            "observation": spaces.Box(low=-np.inf, high=np.inf, shape=(24,), dtype=np.float32),
            "action_mask": spaces.Box(low=0, high=1, shape=(ACTION_SIZE,), dtype=np.int8)
        })

    def reset(self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None):
        """
        Resets the environment to an initial state and returns the initial observation.
        """
        super().reset(seed=seed)
        
        self.game.reset_game()
        self.game.start_hand()
        
        # Advance the game until it's the model's turn
        self.game.opponent_turns_until_player()
        
        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    def step(self, action_idx: int, **kwargs):
        """
        Runs one timestep of the environment's dynamics using the agent's actions.
        """
        # Translate discrete action index to game's native action tuple
        action_tuple = self._action_from_index(action_idx, self.game)
        
        # Advance the underlying game
        draw_table = kwargs.get("draw_table", None)
        tick = kwargs.get("tick", None)
        done, reward, status = self.game.play_step(action_tuple, action_idx, draw_table=draw_table, tick=tick)
        
        terminated = done
        truncated = False 
        
        obs = self._get_obs()
        info = self._get_info(status)
        
        return obs, float(reward), terminated, truncated, info

    def _get_obs(self):
        """Extracts the state vector and legal action mask from the game."""
        state_vec, legal_mask = self.extract_state(self.game)
        return {
            "observation": state_vec.astype(np.float32),
            "action_mask": legal_mask.astype(np.int8)
        }
        
    def _get_info(self, status=None):
        """Extract auxiliary information from the current game state."""
        info = {}
        if status is not None:
            info["status"] = status
            info["hand_won"] = (status.name == "HAND_WON")
            info["game_won"] = (status.name == "GAME_WON")
            
        try:
            player = self.game.players[0]
            snapshot = self.game._get_strength_snapshot(player)
            info["hand_strength"] = float(snapshot.get("hand_strength", 0.0))
            info["state"] = self.game.state.name
        except Exception:
            info["hand_strength"] = 0.0
            info["state"] = "PREFLOP"
            
        return info

    def render(self):
        """
        Render the environment. Not implemented headlessly, UI modes handle their own drawing.
        """
        pass

    def close(self):
        pass

    @staticmethod
    def extract_state(game: Game, perspective_player=None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Encode the current game state into a numeric vector and a legal-action mask.
        Returns (state_vector: np.ndarray, legal_mask: np.ndarray)
        """
        if not game.players:
            # Fallback if no players
            return np.zeros(24, dtype=np.float32), np.ones(ACTION_SIZE, dtype=np.float32)
        player = perspective_player if perspective_player is not None else game.players[0]
        
        # Reorder players so the perspective player is first, preserving relative order
        p_idx = game.players.index(player)
        ordered_players = game.players[p_idx:] + game.players[:p_idx]

        # Numeric features (normalized by 100 Big Blinds to keep inputs ~1.0)
        # Using a constant factor (the big blind) instead of fluctuating max_stack
        bb_value = float(getattr(game, "big_blind_value", 1) or 1)
        norm_factor = max(1.0, bb_value * 100.0)
        
        stack_feat = np.array([player.stack / norm_factor], dtype=np.float32)
        to_call_feat = np.array([(game.to_call or 0) / norm_factor], dtype=np.float32)
        pot_feat = np.array(
            [sum((p.current_bet or 0) for p in game.players) / norm_factor],
            dtype=np.float32,
        )

        # Per-player bets (normalized)
        # Using 3 players as max for the vector size
        bets_list = [p.current_bet / norm_factor for p in ordered_players]
        # Pad bets to always be length 3
        while len(bets_list) < 3:
            bets_list.append(0.0)
        bets = np.array(bets_list[:3], dtype=np.float32)

        # Flags
        flags = np.array(
            [
                bool(player.has_folded),
                bool(player.is_all_in),
                bool(player.had_turn),
            ],
            dtype=np.float32,
        )

        # Helper to map a card to 0..51
        def card_index(c: Card):
            try:
                # Value enum is 2..14, Suit enum is 0..3
                return (c.value.value - 2) * 4 + c.suit.value
            except Exception:
                return 52 # 52 is the padding ID for no card

        # Hole cards (up to 2)
        hole_cards = np.full(2, 52, dtype=np.float32)
        for i, c in enumerate(player.cards[:2]):
            hole_cards[i] = float(card_index(c))

        # Board cards (up to 5)
        board_cards = np.full(5, 52, dtype=np.float32)
        for i, c in enumerate(game.cards_on_table[:5]):
            board_cards[i] = float(card_index(c))

        # Game stage one-hot
        stage_vec = np.zeros(4, dtype=np.float32)
        try:
            stage_index = {
                game.state.PREFLOP: 0,
                game.state.FLOP: 1,
                game.state.TURN: 2,
                game.state.RIVER: 3,
            }.get(game.state, 0)
        except Exception:
            stage_index = 0
        stage_vec[stage_index] = 1.0

        # Strength snapshot from the underlying game logic if available.
        strength_vec = np.zeros(4, dtype=np.float32)
        try:
            snapshot = game._get_strength_snapshot(player)
            strength_vec = np.array(
                [
                    float(snapshot.get("preflop_strength", 0.0)),
                    float(snapshot.get("made_hand_strength", 0.0)),
                    float(snapshot.get("draw_potential", 0.0)),
                    float(snapshot.get("hand_strength", 0.0)),
                ],
                dtype=np.float32,
            )
        except Exception:
            pass

        # Legal action mask
        legal = np.zeros(ACTION_SIZE, dtype=np.float32)

        can_check = (player.current_bet or 0) == (game.to_call or 0)
        can_call = (player.current_bet or 0) < (game.to_call or 0) and player.stack > 0

        legal[0] = 1.0 if can_check else 0.0
        legal[1] = 1.0 if can_call else 0.0

        betting_opened = bool(getattr(game, "_betting_opened", False))
        if player.stack > 0:
            if not betting_opened:
                legal[2] = 1.0
                legal[3] = 1.0
                legal[4] = 1.0
                legal[5] = 1.0
            else:
                # Can raise only if stack has enough to cover the call amount plus a minimum increment
                needed_to_call = (game.to_call or 0) - (player.current_bet or 0)
                # Ensure the player can afford at least the minimum increment above the call
                if player.stack > needed_to_call + (game.big_blind_value or 0):
                    legal[6] = 1.0
                    legal[7] = 1.0
                    legal[8] = 1.0
            legal[9] = 1.0
            
        # Do not allow folding if checking is possible (cost = 0)
        legal[10] = 1.0 if (not player.has_folded and not can_check) else 0.0

        state_vec = np.concatenate(
            [
                stack_feat,
                to_call_feat,
                pot_feat,
                bets,
                flags,
                hole_cards,
                board_cards,
                stage_vec,
                strength_vec,
            ]
        )

        # Pad state_vec to exactly 24 if it's not (e.g. if num players changed)
        # Expected size: 1 + 1 + 1 + 3 + 3 + 2 + 5 + 4 + 4 = 24
        if state_vec.shape[0] < 24:
            state_vec = np.pad(state_vec, (0, 24 - state_vec.shape[0]))
        elif state_vec.shape[0] > 24:
            state_vec = state_vec[:24]

        return state_vec, legal

    @staticmethod
    def _action_amount_for_index(index: int, game: Game) -> int:
        player = game.current_player if game.current_player else game.players[0]
        pot_total = int(sum(p.current_bet or 0 for p in game.players))
        min_inc = max(1, int(getattr(game, "big_blind_value", 1) or 1))

        if index in BET_PCT_BY_INDEX:
            pct = float(BET_PCT_BY_INDEX[index])
            bet_size = int(round(pot_total * pct))
            bet_size = max(bet_size, min_inc)
            return int((player.current_bet or 0) + bet_size)

        if index in RAISE_MULT_BY_INDEX:
            base = max(int(game.to_call or 0), int(player.current_bet or 0))
            mult = int(RAISE_MULT_BY_INDEX[index])
            return int(max(base * mult, base + min_inc))

        if index == ALL_IN_ACTION:
            return int((player.current_bet or 0) + (player.stack or 0))

        return 0

    @staticmethod
    def _action_from_index(index: int, game: Game) -> Tuple[int, int]:
        if index == 0:
            return (0, 0)  # check
        if index == 1:
            return (1, 0)  # call
        if index in BET_ACTIONS or index in RAISE_ACTIONS or index == ALL_IN_ACTION:
            amount = PokerEnv._action_amount_for_index(index, game)
            if amount <= 0:
                player = game.current_player if game.current_player else game.players[0]
                print(f"DEBUG: Action amount is {amount} for index {index}! Player stack: {player.stack}, bet: {player.current_bet}, to_call: {game.to_call}")
            return (int(index), int(amount))
        if index == FOLD_ACTION:
            return (FOLD_ACTION, 0)
        return (0, 0)
