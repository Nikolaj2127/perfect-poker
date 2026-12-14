from dataclasses import dataclass
from collections import deque

@dataclass
class Data():
    def __init__(self, maxlen=10000):
        # Model data
        self.scores = deque(maxlen=maxlen)
        self.mean_scores = deque(maxlen=maxlen)
        self.short_mem_losses = deque(maxlen=maxlen)
        self.long_mem_losses = deque(maxlen=maxlen)
        self.loss_avgs = deque(maxlen=maxlen)
        self.q_values = deque(maxlen=maxlen)
        self.q_means = deque(maxlen=maxlen)
        self.q_maxs = deque(maxlen=maxlen)
        self.eps_ests = deque(maxlen=maxlen)
        self.rewards = deque(maxlen=maxlen)
        self.reward_avgs = deque(maxlen=maxlen)
        # Win/Loss rates
        self.hand_win_rates = deque(maxlen=maxlen)
        self.hand_loss_rates = deque(maxlen=maxlen)
        self.game_win_rates = deque(maxlen=maxlen)
        self.game_loss_rates = deque(maxlen=maxlen)
        # Action rates
        self.check_rates = deque(maxlen=maxlen)
        self.call_rates = deque(maxlen=maxlen)
        self.bet_33_rates = deque(maxlen=maxlen)
        self.bet_50_rates = deque(maxlen=maxlen)
        self.bet_66_rates = deque(maxlen=maxlen)
        self.bet_100_rates = deque(maxlen=maxlen)
        self.raise_2x_rates = deque(maxlen=maxlen)
        self.raise_3x_rates = deque(maxlen=maxlen)
        self.raise_5x_rates = deque(maxlen=maxlen)
        self.all_in_rates = deque(maxlen=maxlen)
        self.fold_rates = deque(maxlen=maxlen)
        # Hand strength data
        self.hand_strengths = deque(maxlen=maxlen)
        self.action_strengths = {i: deque(maxlen=maxlen) for i in range(11)}
        self.action_state_strengths = {
            "PREFLOP": {i: deque(maxlen=maxlen) for i in range(11)},
            "FLOP": {i: deque(maxlen=maxlen) for i in range(11)},
            "TURN": {i: deque(maxlen=maxlen) for i in range(11)},
            "RIVER": {i: deque(maxlen=maxlen) for i in range(11)},
        }
        self.action_state_counts = {
            "PREFLOP": {i: 0 for i in range(11)},
            "FLOP": {i: 0 for i in range(11)},
            "TURN": {i: 0 for i in range(11)},
            "RIVER": {i: 0 for i in range(11)},
        }
        # Hand win loss absolute
        self.hand_win_loss_absolute = deque(maxlen=maxlen)
        self.game_win_loss_absolute = deque(maxlen=maxlen)

        # Debug loss
        self.preds = deque(maxlen=maxlen)
        self.targets = deque(maxlen=maxlen)
        self.losses_before_backprop = deque(maxlen=maxlen)
        
        # PPO specific
        self.actor_losses = deque(maxlen=maxlen)
        self.critic_losses = deque(maxlen=maxlen)
        self.entropies = deque(maxlen=maxlen)
        
        # Recent moving windows for plotting
        self.recent_game_results = deque(maxlen=100)
        self.recent_hand_results = deque(maxlen=500)
        self.recent_actions = deque(maxlen=1000)