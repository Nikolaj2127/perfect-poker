import logging
import random
import os

import numpy as np
import torch
import gymnasium as gym

from src.classes.data import Data
from src.classes.game.game_status import GameStatus
from src.ml_training.env import PokerEnv, ACTION_SIZE
from src.ml_training.agent import Agent
from src.ml_training.helper import (
    plot_data,
)
from src.ml_training.rollout_buffer import RolloutBuffer

logger = logging.getLogger(__name__)

PLOT_EVERY_N_GAMES = 1000
PPO_N_STEPS = 512 # Number of steps to collect per worker before updating

def make_env():
    def _thunk():
        return PokerEnv()
    return _thunk

def train_parallel(num_workers=16, debug=False, seed=123, weight_sync_every_games=50):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    agent = Agent()
    data = Data()
    
    device = agent.device
    
    # Pre-allocate rollout buffer natively using PyTorch Tensors
    agent.rollout_buffer = RolloutBuffer(
        num_steps=PPO_N_STEPS, 
        num_workers=num_workers, 
        state_dim=24, 
        action_dim=ACTION_SIZE, 
        device=device
    )

    # Use SyncVectorEnv to avoid Windows multiprocessing memory overhead (OOM errors)
    envs = gym.vector.SyncVectorEnv([make_env() for _ in range(num_workers)])
    
    obs, info = envs.reset(seed=seed)
    h_states = torch.zeros(1, num_workers, 256, device=device)
    
    games_done = 0
    episode_rewards = np.zeros(num_workers)

    try:
        while True:
            # 1. Centralized GPU Forward Pass 
            actions, next_h_states, log_probs = agent.get_action_batched(obs, h_states)
            
            # 2. Step the vectorized environments
            actions_np = actions.cpu().numpy()
            next_obs, rewards, dones, truncated, infos = envs.step(actions_np)
            
            # 3. Store in Vectorized RolloutBuffer
            state_t = torch.tensor(obs["observation"], dtype=torch.float32, device=device)
            mask_t = torch.tensor(obs["action_mask"], dtype=torch.bool, device=device)
            reward_t = torch.tensor(rewards, dtype=torch.float32, device=device)
            done_t = torch.tensor(dones, dtype=torch.bool, device=device)
            
            agent.rollout_buffer.add(
                state=state_t, 
                mask=mask_t, 
                action=actions, 
                reward=reward_t, 
                done=done_t, 
                log_prob=log_probs, 
                h_state=h_states
            )
            
            # Update metrics for plots/CSV
            for i in range(num_workers):
                act = actions_np[i]
                agent.total_steps += 1
                match act:
                    case 0: agent.checks += 1
                    case 1: agent.calls += 1
                    case 2: agent.bet_33 += 1
                    case 3: agent.bet_50 += 1
                    case 4: agent.bet_66 += 1
                    case 5: agent.bet_100 += 1
                    case 6: agent.raise_2x += 1
                    case 7: agent.raise_3x += 1
                    case 8: agent.raise_5x += 1
                    case 9: agent.all_ins += 1
                    case 10: agent.folds += 1
                
                if isinstance(infos, dict):
                    state_name = infos.get("state", ["PREFLOP"]*num_workers)[i]
                    hand_strength = infos.get("hand_strength", [0.0]*num_workers)[i]
                    
                    data.hand_strengths.append(hand_strength)
                    data.action_strengths[act].append(hand_strength)
                    
                    if state_name not in data.action_state_strengths:
                        data.action_state_strengths[state_name] = {i: [] for i in range(11)}
                    data.action_state_strengths[state_name][act].append(hand_strength)
                    
                    if state_name in data.action_state_counts:
                        data.action_state_counts[state_name][act] += 1
                        data.recent_actions.append((state_name, act, hand_strength))
                        
                # (Rates appending moved outside the loop)

            episode_rewards += rewards
            
            # Process infos/dones
            if isinstance(infos, dict):
                statuses = infos.get("status", [None]*num_workers)
                
                for i in range(num_workers):
                    status = statuses[i]
                    
                    # Hand or Game ends reset the RNN hidden state to prevent leaking logic
                    if status in (GameStatus.HAND_WON, GameStatus.HAND_LOST) or dones[i]:
                        next_h_states[0, i].zero_()
                    
                    if dones[i]:
                        games_done += 1
                        agent.n_games = games_done
                        data.rewards.append(float(episode_rewards[i]))
                        data.scores.append(float(episode_rewards[i]))
                        if len(data.scores) >= 100:
                            data.mean_scores.append(float(np.mean(list(data.scores)[-100:])))
                        episode_rewards[i] = 0.0
                        
                        if status == GameStatus.GAME_WON:
                            agent.wins += 1
                            agent.game_win_losses += 1
                            data.recent_game_results.append(1.0)
                        elif status == GameStatus.GAME_OVER:
                            agent.losses += 1
                            agent.game_win_losses -= 1
                            data.recent_game_results.append(0.0)
                        
                        if games_done % PLOT_EVERY_N_GAMES == 0:
                            avg_reward = np.mean(list(data.rewards)[-100:])
                            print(f"Games done: {games_done}, Recent Avg Reward: {avg_reward:.2f}, Wins: {agent.wins}, Losses: {agent.losses}")
                            plot_data(data, prefix="parallel_")
                            from src.ml_training.helper import write_csv
                            write_csv(agent, data, csv_path="logs/parallel_metrics.csv")
                        elif games_done % 25 == 0:
                            print(f"Games done: {games_done} / {PLOT_EVERY_N_GAMES} (until plot update)")
                            
                        if games_done % 10000 == 0:
                            try:
                                os.makedirs(os.path.join("model", "old_models"), exist_ok=True)
                                snapshot_path = os.path.join("model", "old_models", f"ppo_model_{games_done}.pth")
                                torch.save(agent.model.state_dict(), snapshot_path)
                            except Exception as e:
                                logger.error(f"Failed to save historical snapshot: {e}")

            obs = next_obs
            h_states = next_h_states
            
            # We need to manually append to data arrays just like update_plotting_data does
            # We do this once per batch step, after wins/losses have been updated
            if agent.total_steps > 0:
                game_win_rate = float(agent.wins) / float(agent.wins + agent.losses) if agent.wins + agent.losses > 0 else 0.0
                data.game_win_rates.append(game_win_rate)
                
                game_loss_rate = float(agent.losses) / float(agent.n_games) if agent.n_games > 0 else 0.0
                data.game_loss_rates.append(game_loss_rate)
                
                data.check_rates.append(float(agent.checks) / agent.total_steps)
                data.call_rates.append(float(agent.calls) / agent.total_steps)
                data.bet_33_rates.append(float(agent.bet_33) / agent.total_steps)
                data.bet_50_rates.append(float(agent.bet_50) / agent.total_steps)
                data.bet_66_rates.append(float(agent.bet_66) / agent.total_steps)
                data.bet_100_rates.append(float(agent.bet_100) / agent.total_steps)
                data.raise_2x_rates.append(float(agent.raise_2x) / agent.total_steps)
                data.raise_3x_rates.append(float(agent.raise_3x) / agent.total_steps)
                data.raise_5x_rates.append(float(agent.raise_5x) / agent.total_steps)
                data.all_in_rates.append(float(agent.all_ins) / agent.total_steps)
                data.fold_rates.append(float(agent.folds) / agent.total_steps)
                
                data.hand_win_loss_absolute.append(agent.hand_win_losses)
                data.game_win_loss_absolute.append(agent.game_win_losses)
                
                hand_win_rate = float(agent.hand_wins) / float(agent.hand_wins + agent.hand_losses) if agent.hand_wins + agent.hand_losses > 0 else 0.0
                data.hand_win_rates.append(hand_win_rate)
                
                hand_loss_rate = float(agent.hand_losses) / float(agent.hand_wins + agent.hand_losses) if agent.hand_wins + agent.hand_losses > 0 else 0.0
                data.hand_loss_rates.append(hand_loss_rate)
                
                data.eps_ests.append(0.0)
                data.reward_avgs.append(float(np.mean(data.rewards)) if data.rewards else 0.0)

            
            # 4. PPO Update on GPU
            if agent.rollout_buffer.full:
                # Need next_value and next_done for GAE baseline calculations
                with torch.no_grad():
                    state_t = torch.tensor(obs["observation"], dtype=torch.float32, device=device).unsqueeze(1)
                    mask_t = torch.tensor(obs["action_mask"], dtype=torch.bool, device=device).unsqueeze(1)
                    _, next_value, _ = agent.model(state_t, h_states, legal_mask=mask_t)
                    next_value = next_value.squeeze(-1).squeeze(1) # shape: (num_workers)
                    next_done_t = torch.tensor(dones, dtype=torch.bool, device=device)
                    
                loss_dict = agent.train_on_rollout(next_value, next_done_t)
                
                if loss_dict is not None:
                    data.actor_losses.append(loss_dict["actor_loss"])
                    data.critic_losses.append(loss_dict["critic_loss"])
                    data.entropies.append(loss_dict["entropy"])
                    data.long_mem_losses.append(loss_dict["total_loss"])
                    
                    try:
                        agent.model.save()
                    except Exception:
                        pass
                        
    except KeyboardInterrupt:
        logger.info("Training interrupted manually.")
    finally:
        envs.close()
