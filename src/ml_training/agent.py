"""
Agent — poker playing policy backed by an Actor-Critic PPO model.

This module contains only the Agent class (policy, action selection, 
and PPO training invocation). State encoding and action mapping have been 
moved to the PokerEnv.
"""

import logging
import os
import random

import numpy as np
import torch

from src.ml_training.ppo_model import PokerActorCritic, PPOTrainer
from src.ml_training.rollout_buffer import RolloutBuffer
from .nn_helper import get_device
from src.ml_training.env import ACTION_SIZE

# ---------------------------------------------------------------------------
# Hyperparameters & constants
# ---------------------------------------------------------------------------

LR = 3e-4
PPO_EPOCHS = 4
PPO_MINI_BATCH_SIZE = 64
TRAIN_EVERY_N_GAMES = 1
LOG_EVERY_UPDATES = 20000
OPPONENT_MODEL_SYNC_RATE = 2000

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class Agent:
    def __init__(self):
        # Statistics counters
        self.n_games = 0
        self.wins = 0
        self.losses = 0
        self.hand_wins = 0
        self.hand_losses = 0
        self.hand_win_losses = 0
        self.game_win_losses = 0
        self.bet_33 = 0
        self.bet_50 = 0
        self.bet_66 = 0
        self.bet_100 = 0
        self.raise_2x = 0
        self.raise_3x = 0
        self.raise_5x = 0
        self.checks = 0
        self.calls = 0
        self.folds = 0
        self.all_ins = 0
        self.total_steps = 0

        self.device = get_device()
        self.current_hand_transitions = []
        self.current_game_transitions = []
        self.epsilon = 0  # control randomness
        self.gamma = 0.99  # discount rate

        # On-policy rollout buffer: collects trajectories from the current policy,
        # used for training, then cleared.
        self.rollout_buffer = None

        # input_size = 3 (stack,to_call,pot) + N (per-player bets) + 3 flags
        #            + 52 (hole) + 52 (board) + 4 (stage) + 4 (strength snapshot)
        #            = 24 for N=3
        self.model = PokerActorCritic(numeric_dim=17, num_cards=7, action_dim=ACTION_SIZE, hidden_dim=256)
        model_path = os.path.join("model", "ppo_model.pth")
        if os.path.exists(model_path):
            try:
                self.model.load_state_dict(
                    torch.load(model_path, map_location=self.device)
                )
                logger.info(f"Loaded existing model from {model_path}")
            except Exception as e:
                logger.warning(f"Failed to load model {model_path}: {e}")
        self.model.to(self.device)
        self.trainer = PPOTrainer(self.model, lr=LR, gamma=self.gamma)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train_on_rollout(self, next_value, next_done):
        """Train PPO on the current rollout buffer, then clear it (on-policy)."""
        if not getattr(self.rollout_buffer, 'full', False):
            return None

        if self.trainer is None:
            logger.error("Trainer is None")
            return None

        loss_dict = self.trainer.train_ppo_epochs(
            self.rollout_buffer,
            next_value=next_value,
            next_done=next_done,
            n_epochs=PPO_EPOCHS,
            mini_batch_size=PPO_MINI_BATCH_SIZE,
        )

        return loss_dict

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    @torch.no_grad()
    def get_action_batched(self, obs: dict, h_states: torch.Tensor):
        """Return a batch of action indices using masked-softmax over model logits.
        
        Args:
            obs: dict of numpy arrays, e.g. from AsyncVectorEnv
                 obs['observation'] shape: (num_workers, 24)
                 obs['action_mask'] shape: (num_workers, 11)
            h_states: torch.Tensor of shape (1, num_workers, 256)
        
        Returns:
            actions: torch.Tensor of shape (num_workers,)
            new_h_states: torch.Tensor of shape (1, num_workers, 256)
            log_probs: torch.Tensor of shape (num_workers,)
        """
        state_vec = obs["observation"]
        legal = obs["action_mask"]
        
        # model expects (batch_size, seq_len, input_dim)
        state_t = torch.tensor(state_vec, dtype=torch.float32, device=self.device).unsqueeze(1)
        legal_t = torch.tensor(legal, dtype=torch.bool, device=self.device).unsqueeze(1)
        
        logits, _, new_h_states = self.model(state_t, h_states, legal_mask=legal_t)
        
        logits = logits.squeeze(1) # (num_workers, action_size)
        legal_t = legal_t.squeeze(1)
        
        # Replace NaNs in logits with a large negative number
        logits = torch.nan_to_num(logits, nan=-1e5)
        
        # Sample actions
        dist = torch.distributions.Categorical(logits=logits)
        actions = dist.sample()
        
        # DEBUG: Check if we sampled an illegal move
        for i in range(actions.shape[0]):
            a = actions[i].item()
            if not legal_t[i, a].item():
                print(f"DEBUG: Worker {i} sampled illegal action {a}! Mask: {legal_t[i].tolist()} Logits: {logits[i].tolist()}")

        log_probs = dist.log_prob(actions)
        
        return actions, new_h_states, log_probs

    def get_action(self, obs: dict, h_state):
        """Return a single action index using masked-softmax over model logits.

        `obs` must be a dictionary with 'observation' and 'action_mask' keys.
        """
        try:
            state_vec = obs["observation"]
            legal = obs["action_mask"]
        except Exception:
            # fallback
            legal = np.ones(ACTION_SIZE, dtype=np.bool_)
            state_vec = np.zeros(24, dtype=np.float32)

        # prepare input tensor
        state_t = torch.tensor(state_vec, dtype=torch.float32, device=self.device).unsqueeze(0).unsqueeze(0)
        legal_t = torch.tensor(np.array(legal, dtype=np.bool_), dtype=torch.bool, device=self.device).unsqueeze(0).unsqueeze(0)

        # get logits from model (support torch modules or .predict)
        try:
            logits, _, new_h_state = self.model(state_t, h_state, legal_mask=legal_t)
        except Exception as e:
            logger.error(f"Error in model forward pass: {e}")
            legal_idxs = [i for i, v in enumerate(legal) if v]
            action = int(random.choice(legal_idxs)) if legal_idxs else 0
            return action, h_state, 0.0 # Return 0.0 for log_prob if random, keep old h_state

        if isinstance(logits, torch.Tensor):
            logits = logits.squeeze(0).squeeze(0)
        else:
            logits = torch.tensor(logits, dtype=torch.float32, device=self.device).squeeze(0).squeeze(0)

        # Replace NaNs in logits with a large negative number to avoid Categorical errors
        logits = torch.nan_to_num(logits, nan=-1e5)

        # PPO uses categorical distribution to sample actions
        dist = torch.distributions.Categorical(logits=logits)
        action_idx = dist.sample()
        log_prob = dist.log_prob(action_idx)

        return int(action_idx.item()), new_h_state, float(log_prob.item())
