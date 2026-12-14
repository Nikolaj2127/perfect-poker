import os
import random
import glob
import logging
import numpy as np
import torch

from src.ml_training.env import PokerEnv, ACTION_SIZE
from src.ml_training.ppo_model import PokerActorCritic

logger = logging.getLogger(__name__)

# Biases applied to raw logits for different playstyles
# Actions: 0: Check, 1: Call, 2-5: Bets, 6-8: Raises, 9: All-in, 10: Fold

TIGHT_BIAS = np.zeros(ACTION_SIZE, dtype=np.float32)
TIGHT_BIAS[10] = 2.0  # Boost fold significantly
TIGHT_BIAS[1] = -1.0  # Penalize call
TIGHT_BIAS[6:9] = 1.0 # Boost raise (tight-aggressive)

LOOSE_BIAS = np.zeros(ACTION_SIZE, dtype=np.float32)
LOOSE_BIAS[10] = -2.0 # Penalize fold significantly
LOOSE_BIAS[1] = 2.0   # Boost call
LOOSE_BIAS[2:6] = 1.0 # Boost bet

OPPONENT_PROFILES = [
    "recent",
    "recent_tight",
    "recent_loose",
    "historical",
    "historical_tight",
    "historical_loose",
    "heuristic_gto",
    "random"
]

class OpponentManager:
    def __init__(self, device="cpu"):
        self.device = device
        self.recent_model = None
        self.historical_model = None
        self.hidden_states = {}
        
        # Load one historical model into memory to use for this session/game
        self._load_random_historical()
        
        # Load the most recent model
        self._load_recent_model()

    def _load_recent_model(self):
        recent_path = os.path.join("model", "ppo_model.pth")
        if os.path.exists(recent_path):
            try:
                model = PokerActorCritic(numeric_dim=17, num_cards=7, action_dim=ACTION_SIZE, hidden_dim=256)
                model.load_state_dict(torch.load(recent_path, map_location=self.device))
                model.eval()
                model.to(self.device)
                self.recent_model = model
                logger.info(f"Loaded recent model from {recent_path}")
            except Exception as e:
                logger.warning(f"Failed to load recent model {recent_path}: {e}")

    def _load_random_historical(self):
        models_dir = os.path.join("model", "old_models")
        if os.path.exists(models_dir):
            paths = glob.glob(os.path.join(models_dir, "ppo_model_*.pth"))
            if paths:
                # Sort by modification time (oldest first)
                paths.sort(key=os.path.getmtime)
                # Linear weighting: newer models have higher weights (1, 2, 3... N)
                weights = [i + 1 for i in range(len(paths))]
                chosen_path = random.choices(paths, weights=weights, k=1)[0]
                try:
                    model = PokerActorCritic(numeric_dim=17, num_cards=7, action_dim=ACTION_SIZE, hidden_dim=256)
                    model.load_state_dict(torch.load(chosen_path, map_location=self.device))
                    model.eval()
                    model.to(self.device)
                    self.historical_model = model
                    logger.info(f"Loaded historical model from {chosen_path}")
                except Exception as e:
                    logger.warning(f"Failed to load historical model {chosen_path}: {e}")

    def sync_recent_model(self, model):
        """Update the recent model snapshot via deepcopy/CPU transfer."""
        import io
        buffer = io.BytesIO()
        torch.save(model.state_dict(), buffer)
        buffer.seek(0)
        state = torch.load(buffer, map_location=self.device)
        
        if self.recent_model is None:
            self.recent_model = PokerActorCritic(numeric_dim=17, num_cards=7, action_dim=ACTION_SIZE, hidden_dim=256)
        
        self.recent_model.load_state_dict(state)
        self.recent_model.eval()
        self.recent_model.to(self.device)
        
        # Randomly rotate the historical model when we sync the recent one
        self._load_random_historical()

    def reset_hidden_states(self):
        self.hidden_states = {}

    def assign_profiles(self, players):
        """Assign a weighted random profile to each non-hero player."""
        # Advanced Opponent Sampling Weights:
        # - 50% Self-Play (Recent + Historical)
        # - 20% GTO Heuristic (to anchor fundamental poker strategy)
        # - 20% Biased Playstyles (to learn exploitation of tight/loose players)
        # - 10% Pure Random (for occasional robust exploration)
        weights = {
            "recent": 0.25,
            "historical": 0.25,
            "heuristic_gto": 0.20,
            "recent_tight": 0.05,
            "recent_loose": 0.05,
            "historical_tight": 0.05,
            "historical_loose": 0.05,
            "random": 0.10
        }
        
        profiles = list(weights.keys())
        probs = list(weights.values())
        
        for i, player in enumerate(players):
            if i == 0:
                player.profile = "hero"
            else:
                player.profile = random.choices(profiles, weights=probs, k=1)[0]
                logger.debug(f"Assigned profile {player.profile} to {player.name}")

    def get_action(self, game, player):
        profile = getattr(player, "profile", "random")
        
        if profile == "random":
            return self._random_action(game, player)
            
        if profile == "heuristic_gto":
            return self._heuristic_gto_action(game, player)
            
        is_tight = "tight" in profile
        is_loose = "loose" in profile
        is_historical = "historical" in profile
        
        model = self.historical_model if is_historical else self.recent_model
        
        # Fallback if model not available
        if model is None:
            # Try recent model if historical is missing
            model = self.recent_model 
            if model is None:
                return self._random_action(game, player)
                
        return self._ai_action(game, player, model, is_tight, is_loose)

    def _random_action(self, game, player):
        _, legal = PokerEnv.extract_state(game, perspective_player=player)
        legal_idxs = [i for i, v in enumerate(legal) if v]
        if not legal_idxs:
            return (0, 0)
        action_idx = int(random.choice(legal_idxs))
        return self._action_tuple_from_index(action_idx, game, player)

    def _heuristic_gto_action(self, game, player):
        _, legal = PokerEnv.extract_state(game, perspective_player=player)
        legal_idxs = [i for i, v in enumerate(legal) if v]
        if not legal_idxs:
            return (0, 0)
            
        try:
            snapshot = game._get_strength_snapshot(player)
            preflop_strength = float(snapshot.get("preflop_strength", 0.0))
            hand_strength = float(snapshot.get("hand_strength", 0.0))
            draw_potential = float(snapshot.get("draw_potential", 0.0))
        except Exception:
            preflop_strength = 0.5
            hand_strength = 0.5
            draw_potential = 0.0
            
        pot = sum((p.current_bet or 0) for p in game.players)
        to_call = (game.to_call or 0) - (player.current_bet or 0)
        
        is_preflop = len(game.cards_on_table) == 0
        
        # Consider a bet large if it's > 40% of stack or > 10 BBs
        facing_large_bet = to_call > (player.stack * 0.4) or to_call > 10 * getattr(game, "big_blind_value", 1)
        
        strength = preflop_strength if is_preflop else min(1.0, hand_strength + draw_potential * 0.4)
        pot_odds = to_call / max(1.0, float(pot + to_call))
        
        chosen_action = None
        
        if facing_large_bet:
            if strength > 0.85:
                # Premium hands - push or call
                if 9 in legal_idxs: chosen_action = 9
                elif 8 in legal_idxs: chosen_action = 8
                elif 7 in legal_idxs: chosen_action = 7
                elif 1 in legal_idxs: chosen_action = 1
            else:
                if 10 in legal_idxs: chosen_action = 10
                elif 0 in legal_idxs: chosen_action = 0
                
        else:
            if strength > 0.75:
                # Value bet / Raise
                raises = [a for a in legal_idxs if a in {6, 7, 8}]
                bets = [a for a in legal_idxs if a in {2, 3, 4, 5}]
                if raises: chosen_action = random.choice(raises)
                elif bets: chosen_action = random.choice(bets)
                elif 1 in legal_idxs: chosen_action = 1
                
            elif strength > pot_odds + 0.15:
                # Margin call / check
                if 0 in legal_idxs: chosen_action = 0
                elif 1 in legal_idxs: chosen_action = 1
                
            elif strength > 0.45 and 0 in legal_idxs:
                # Free card
                chosen_action = 0
                
            else:
                # Fold if we have to pay, otherwise check
                if to_call > 0 and 10 in legal_idxs:
                    # occasional bluff if we have some draw?
                    if random.random() < 0.05 and any(a in legal_idxs for a in {2,3,4,6}):
                        bluffs = [a for a in legal_idxs if a in {2,3,4,6}]
                        chosen_action = random.choice(bluffs)
                    else:
                        chosen_action = 10
                elif 0 in legal_idxs:
                    chosen_action = 0
                    
        if chosen_action is None or chosen_action not in legal_idxs:
            chosen_action = random.choice(legal_idxs)
            
        return self._action_tuple_from_index(chosen_action, game, player)

    def _ai_action(self, game, player, model, is_tight, is_loose):
        state_vec, legal = PokerEnv.extract_state(game, perspective_player=player)
        state_t = torch.tensor(state_vec, dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(0)

        if player.name not in self.hidden_states:
            self.hidden_states[player.name] = torch.zeros(1, 1, 256, device=self.device)
        
        h_in = self.hidden_states[player.name]

        with torch.no_grad():
            logits, value, new_h = model(state_t, h_in)
            logits = logits.squeeze(0).squeeze(0)
            self.hidden_states[player.name] = new_h

        # Apply biases
        if is_tight:
            logits += torch.tensor(TIGHT_BIAS, device=self.device)
        elif is_loose:
            logits += torch.tensor(LOOSE_BIAS, device=self.device)

        mask = torch.tensor(np.array(legal, dtype=np.bool_), dtype=torch.bool, device=logits.device)
        masked_logits = logits.masked_fill(~mask, -1e5)
        probs = torch.softmax(masked_logits, dim=-1)
        action_idx = int(torch.argmax(probs).item())

        return self._action_tuple_from_index(action_idx, game, player)

    def _action_tuple_from_index(self, action_idx: int, game, player) -> tuple[int, int]:
        from src.ml_training.env import BET_ACTIONS, RAISE_ACTIONS, ALL_IN_ACTION, FOLD_ACTION
        amount = 0
        if action_idx in BET_ACTIONS or action_idx in RAISE_ACTIONS or action_idx == ALL_IN_ACTION:
            pot_total = int(sum(p.current_bet or 0 for p in game.players))
            min_inc = max(1, int(getattr(game, "big_blind_value", 1) or 1))
            
            from src.ml_training.env import BET_PCT_BY_INDEX, RAISE_MULT_BY_INDEX
            
            if action_idx in BET_PCT_BY_INDEX:
                pct = float(BET_PCT_BY_INDEX[action_idx])
                bet_size = int(round(pot_total * pct))
                bet_size = max(bet_size, min_inc)
                amount = int((player.current_bet or 0) + bet_size)
            elif action_idx in RAISE_MULT_BY_INDEX:
                base = max(int(game.to_call or 0), int(player.current_bet or 0))
                mult = int(RAISE_MULT_BY_INDEX[action_idx])
                amount = int(max(base * mult, base + min_inc))
            elif action_idx == ALL_IN_ACTION:
                amount = int((player.current_bet or 0) + (player.stack or 0))
                
        return (int(action_idx), int(amount))
