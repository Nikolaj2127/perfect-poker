"""
Training loop for single-process poker agent training.
"""

import logging
import os
import torch
import numpy as np
from collections import deque

from src.classes.data import Data
from src.classes.game.game_status import GameStatus
from src.ui.poker_ui_ai import PokerUIAI
from src.ml_training.agent import Agent, TRAIN_EVERY_N_GAMES, OPPONENT_MODEL_SYNC_RATE, LOG_EVERY_UPDATES
from src.ml_training.env import PokerEnv, ACTION_SIZE
from src.ml_training.helper import (
    update_plotting_data,
    plot_data,
    write_csv,
)

logger = logging.getLogger(__name__)

def train(MODE, debug: bool):
    """Run single-process training loop."""
    data = Data()
    recent_game_results = deque(maxlen=100)

    env = PokerEnv()
    agent = Agent()
    from src.ml_training.rollout_buffer import RolloutBuffer
    from src.ml_training.env import ACTION_SIZE
    agent.rollout_buffer = RolloutBuffer(num_steps=128, num_workers=1, state_dim=24, action_dim=ACTION_SIZE, device=agent.device)

    if MODE == "ui":
        ui_game = PokerUIAI(env.game)
        draw_table = ui_game.draw_table
        tick = ui_game.clock.tick
    elif MODE == "cli":
        draw_table = None
        tick = None
    else:
        raise ValueError(f"Invalid MODE: {MODE}")

    episode_reward = 0.0
    episode_hand_strength_total = 0.0
    episode_hand_strength_steps = 0

    agent_hidden_state = torch.zeros(1, 1, 256, device=agent.device)
    hand_start_h_state = agent_hidden_state.detach().clone()
    game_start_h_state = agent_hidden_state.detach().clone()

    obs, info = env.reset()

    while True:
        agent.total_steps += 1
        
        hand_strength = info.get("hand_strength", 0.0)
        episode_hand_strength_total += hand_strength
        episode_hand_strength_steps += 1

        state_name = getattr(env.game.state, "name", str(env.game.state)).upper()

        action_idx, agent_hidden_state, log_prob = agent.get_action(obs, agent_hidden_state)

        # Prepare tensors for buffer
        state_t = torch.tensor(obs["observation"], dtype=torch.float32, device=agent.device).unsqueeze(0)
        mask_t = torch.tensor(obs["action_mask"], dtype=torch.bool, device=agent.device).unsqueeze(0)
        
        # Action is expected as a batch, so we need to unsqueeze
        action_t = torch.tensor([action_idx], dtype=torch.long, device=agent.device)
        log_prob_t = torch.tensor([log_prob], dtype=torch.float32, device=agent.device)
        h_state_b = agent_hidden_state # (1, 1, 256)

        next_obs, reward, done, truncated, next_info = env.step(action_idx, draw_table=draw_table, tick=tick)

        reward_t = torch.tensor([reward], dtype=torch.float32, device=agent.device)
        done_t = torch.tensor([done], dtype=torch.bool, device=agent.device)

        agent.rollout_buffer.add(
            state=state_t, 
            mask=mask_t, 
            action=action_t, 
            reward=reward_t, 
            done=done_t, 
            log_prob=log_prob_t, 
            h_state=h_state_b
        )

        if not done:
            data.long_mem_losses.append(data.long_mem_losses[-1] if data.long_mem_losses else 0.0)
            data.actor_losses.append(data.actor_losses[-1] if data.actor_losses else 0.0)
            data.critic_losses.append(data.critic_losses[-1] if data.critic_losses else 0.0)
            data.entropies.append(data.entropies[-1] if data.entropies else 0.0)
        
        data.rewards.append(float(reward))
        episode_reward += float(reward)

        # Process hand end
        if next_info.get("status") in (GameStatus.HAND_WON, GameStatus.HAND_LOST):
            if next_info["status"] == GameStatus.HAND_WON:
                agent.hand_wins += 1
                agent.hand_win_losses += 1
            elif next_info["status"] == GameStatus.HAND_LOST:
                agent.hand_losses += 1
                agent.hand_win_losses -= 1

            # Reset GRU state for the next hand
            agent_hidden_state = torch.zeros(1, 1, 256, device=agent.device)

        update_plotting_data(
            agent=agent,
            state_name=state_name,
            action_idx=action_idx,
            hand_strength=hand_strength,
            s_vec=obs["observation"],
            data=data,
            action_size=ACTION_SIZE,
        )

        if debug:
            write_csv(agent, data)

        # Process game end
        if done:
            data.scores.append(episode_reward)
            data.mean_scores.append(float(np.mean(data.scores[-100:])))

            agent.n_games += 1

            if agent.n_games % OPPONENT_MODEL_SYNC_RATE == 0:
                env.game.sync_frozen_model(agent.model)

            if next_info.get("status") == GameStatus.GAME_WON:
                agent.wins += 1
                agent.game_win_losses += 1
                try:
                    agent.model.save()
                except Exception:
                    logger.error("Could not save model")
                    
            if agent.n_games % 1000 == 0:
                try:
                    os.makedirs(os.path.join("model", "old_models"), exist_ok=True)
                    snapshot_path = os.path.join("model", "old_models", f"ppo_model_{agent.n_games}.pth")
                    torch.save(agent.model.state_dict(), snapshot_path)
                    logger.info(f"Saved historical snapshot to {snapshot_path}")
                except Exception as e:
                    logger.error(f"Failed to save historical snapshot: {e}")
                    
            elif next_info.get("status") == GameStatus.GAME_OVER:
                agent.losses += 1
                agent.game_win_losses -= 1

            # Reset GRU state for the next game
            agent_hidden_state = torch.zeros(1, 1, 256, device=agent.device)

            # Env automatically resets at end of game when next loop starts? No!
            # We must explicitly call env.reset() at the end of the episode.
            obs, info = env.reset()

            recent_game_results.append(1 if next_info.get("status") == GameStatus.GAME_WON else 0)

            if len(recent_game_results) >= 10:
                recent_win_rate = sum(recent_game_results) / len(recent_game_results)
                print(
                    f"Game {agent.n_games} | "
                    f"recent_win_rate={recent_win_rate:.2%} | "
                    f"overall_win_rate={(agent.wins / agent.n_games) if agent.n_games else 0:.2%}"
                )

            print("Game", agent.n_games, next_info.get("status"), reward, action_idx)
            
            episode_reward = 0.0
            episode_hand_strength_total = 0.0
            episode_hand_strength_steps = 0
            
        else:
            # If not done, update obs for next step
            obs = next_obs
            info = next_info

        # On-policy PPO training
        if agent.rollout_buffer.full:
            with torch.no_grad():
                # Get next value
                state_t = torch.tensor(obs["observation"], dtype=torch.float32, device=agent.device).unsqueeze(0).unsqueeze(0)
                mask_t = torch.tensor(obs["action_mask"], dtype=torch.bool, device=agent.device).unsqueeze(0).unsqueeze(0)
                _, next_value, _ = agent.model(state_t, agent_hidden_state, legal_mask=mask_t)
                next_value = next_value.squeeze(-1).squeeze(1)
                next_done_t = torch.tensor([done], dtype=torch.bool, device=agent.device)
            
            loss_dict = agent.train_on_rollout(next_value, next_done_t)
            if loss_dict is not None:
                data.long_mem_losses.append(loss_dict["total_loss"])
                data.actor_losses.append(loss_dict["actor_loss"])
                data.critic_losses.append(loss_dict["critic_loss"])
                data.entropies.append(loss_dict["entropy"])

        if agent.total_steps % LOG_EVERY_UPDATES == 0:

            plot_data(data)
            plot_training_loss(data=data, save_path="logs/training_loss.png")
            
            from src.ml_training.helper import plot_entropy
            plot_entropy(data=data, save_path="logs/training_entropy.png")

            try:
                plot_q_values_and_loss(
                    data=data,
                    save_path="logs/training_q_and_loss_single.png",
                )
            except Exception:
                logger.exception("Failed to update single q/loss plot")
