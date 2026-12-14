from __future__ import annotations

import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import os
from typing import TYPE_CHECKING
import logging
logger = logging.getLogger(__name__)

from src.classes.data import Data

if TYPE_CHECKING:
    from src.ml_training.agent import Agent

def clear_logs():
    import glob
    import os
    os.makedirs("logs", exist_ok=True)
    for f in glob.glob("logs/*.png") + glob.glob("logs/*.csv"):
        try:
            os.remove(f)
        except Exception as e:
            logger.warning(f"Could not delete old log file {f}: {e}")

def plot_data(data, prefix=""):
    plot_training_progress_wins_losses_absolute(
        data=data, save_path=f"logs/{prefix}training_progress_wins_losses_absolute.png"
    )
    if any(
        len(bucket)
        for state in data.action_state_strengths.values()
        for bucket in state.values()
    ):
        plot_training_progress_action_game_states(
            data=data,
            save_path=f"logs/{prefix}training_progress_action_game_states.png",
        )
    plot_action_rates(
        data=data, save_path=f"logs/{prefix}training_progress_action_rates.png"
    )
    plot_ppo_metrics(
        data=data, save_path=f"logs/{prefix}training_progress_ppo_metrics.png"
    )
    plot_action_game_states_stacked(
        data=data, save_path=f"logs/{prefix}action_game_states_stacked.png"
    )
    plot_rewards(
        data=data, save_path=f"logs/{prefix}training_progress_rewards.png"
    )
    plot_win_rates(
        data=data, save_path=f"logs/{prefix}training_progress_win_rates.png"
    )
    
    # Recent 100 metrics
    plot_recent_action_game_states_stacked(data, save_path=f"logs/{prefix}recent_action_game_states_stacked.png")
    plot_recent_action_strengths(data, save_path=f"logs/{prefix}recent_action_strengths.png")
    plot_recent_metrics(data, save_path_prefix=prefix)
    
    plot_training_progress_action_strengths(data, save_path=f"logs/{prefix}training_progress_action_strengths.png")

def update_plotting_data(
    agent,
    state_name,
    action_idx,
    hand_strength,
    s_vec,
    data: Data,
    action_size: int,
):
    match action_idx:
        case 0:
            agent.checks += 1
        case 1:
            agent.calls += 1
        case 2:
            agent.bet_33 += 1
        case 3:
            agent.bet_50 += 1
        case 4:
            agent.bet_66 += 1
        case 5:
            agent.bet_100 += 1
        case 6:
            agent.raise_2x += 1
        case 7:
            agent.raise_3x += 1
        case 8:
            agent.raise_5x += 1
        case 9:
            agent.all_ins += 1
        case 10:
            agent.folds += 1

    if state_name not in data.action_state_strengths:
        data.action_state_strengths[state_name] = {i: [] for i in range(action_size)}

    data.action_strengths[action_idx].append(hand_strength)
    data.action_state_strengths[state_name][action_idx].append(hand_strength)

    data.hand_win_loss_absolute.append(agent.hand_win_losses)
    data.game_win_loss_absolute.append(agent.game_win_losses)

    loss_avg = float(sum(data.short_mem_losses) / len(data.short_mem_losses)) if len(data.short_mem_losses) > 0 else 0.0
    hand_win_rate = (
        float(agent.hand_wins) / float(agent.hand_wins + agent.hand_losses)
        if agent.hand_wins + agent.hand_losses > 0
        else 0.0
    )
    data.hand_win_rates.append(hand_win_rate)

    hand_loss_rate = (
        float(agent.hand_losses) / float(agent.hand_wins + agent.hand_losses)
        if agent.hand_wins + agent.hand_losses > 0
        else 0.0
    )
    data.hand_loss_rates.append(hand_loss_rate)

    game_win_rate = (
        float(agent.wins) / float(agent.n_games) if agent.n_games > 0 else 0.0
    )
    data.game_win_rates.append(game_win_rate)

    game_loss_rate = (
        float(agent.losses) / float(agent.n_games) if agent.n_games > 0 else 0.0
    )
    data.game_loss_rates.append(game_loss_rate)

    check_rate = (
        float(agent.checks) / float(agent.total_steps) if agent.total_steps > 0 else 0.0
    )
    data.check_rates.append(check_rate)

    call_rate = (
        float(agent.calls) / float(agent.total_steps) if agent.total_steps > 0 else 0.0
    )
    data.call_rates.append(call_rate)

    bet_33_rate = (
        float(agent.bet_33) / float(agent.total_steps)
        if agent.total_steps > 0
        else 0.0
    )
    data.bet_33_rates.append(bet_33_rate)

    bet_50_rate = (
        float(agent.bet_50) / float(agent.total_steps)
        if agent.total_steps > 0
        else 0.0
    )
    data.bet_50_rates.append(bet_50_rate)

    bet_66_rate = (
        float(agent.bet_66) / float(agent.total_steps)
        if agent.total_steps > 0
        else 0.0
    )
    data.bet_66_rates.append(bet_66_rate)

    bet_100_rate = (
        float(agent.bet_100) / float(agent.total_steps)
        if agent.total_steps > 0
        else 0.0
    )
    data.bet_100_rates.append(bet_100_rate)

    raise_2x_rate = (
        float(agent.raise_2x) / float(agent.total_steps)
        if agent.total_steps > 0
        else 0.0
    )
    data.raise_2x_rates.append(raise_2x_rate)

    raise_3x_rate = (
        float(agent.raise_3x) / float(agent.total_steps)
        if agent.total_steps > 0
        else 0.0
    )
    data.raise_3x_rates.append(raise_3x_rate)

    raise_5x_rate = (
        float(agent.raise_5x) / float(agent.total_steps)
        if agent.total_steps > 0
        else 0.0
    )
    data.raise_5x_rates.append(raise_5x_rate)

    all_in_rate = (
        float(agent.all_ins) / float(agent.total_steps)
        if agent.total_steps > 0
        else 0.0
    )
    data.all_in_rates.append(all_in_rate)

    fold_rate = (
        float(agent.folds) / float(agent.total_steps) if agent.total_steps > 0 else 0.0
    )
    data.fold_rates.append(fold_rate)

    data.hand_strengths.append(hand_strength)

    data.loss_avgs.append(
        float(sum(data.short_mem_losses) / len(data.short_mem_losses)) if data.short_mem_losses else 0.0
    )

    try:
        with torch.no_grad():
            state_t = torch.tensor(
                s_vec, dtype=torch.float32, device=agent.device
            ).unsqueeze(0).unsqueeze(0)
            h_in = torch.zeros(1, 1, 256, device=agent.device)
            q_vals, _, _ = agent.model(state_t, h_in)
            data.q_values.append(q_vals)
            data.q_means.append(float(q_vals.mean().item()))
            data.q_maxs.append(float(q_vals.max().item()))
    except Exception as e:
        logger.error(f"Could not record q values: {e}")

    data.eps_ests.append(max(0.0, min(1.0, (80 - agent.n_games) / 200.0)))
    data.reward_avgs.append(
        float(sum(data.rewards) / len(data.rewards)) if data.rewards else 0.0
    )


def plot_action_rates(data: Data, save_path: str):
    fig, ax = plt.subplots(figsize=(15, 6))

    fig.suptitle("Action Rates Over Time", fontsize=16, fontweight="bold")
    ax.set_xlabel("Update")
    ax.set_ylabel("Rate")

    if data.check_rates: ax.plot(data.check_rates, label="Checks", color="#1f77b4", linewidth=1.5)
    if data.call_rates: ax.plot(data.call_rates, label="Calls", color="#ff7f0e", linewidth=1.5)
    if data.bet_33_rates: ax.plot(data.bet_33_rates, label="Bet 33%", color="#9467bd", linewidth=1.5)
    if data.bet_50_rates: ax.plot(data.bet_50_rates, label="Bet 50%", color="#99d627", linewidth=1.5)
    if data.bet_66_rates: ax.plot(data.bet_66_rates, label="Bet 66%", color="#2ca02c", linewidth=1.5)
    if data.bet_100_rates: ax.plot(data.bet_100_rates, label="Bet 100%", color="#17becf", linewidth=1.5)
    if data.raise_2x_rates: ax.plot(data.raise_2x_rates, label="Raise 2x", color="#ff9896", linewidth=1.5)
    if data.raise_3x_rates: ax.plot(data.raise_3x_rates, label="Raise 3x", color="#c49c94", linewidth=1.5)
    if data.raise_5x_rates: ax.plot(data.raise_5x_rates, label="Raise 5x", color="#8c564b", linewidth=1.5)
    if data.all_in_rates: ax.plot(data.all_in_rates, label="All-ins", color="#d5e72e", linewidth=1.5)
    if data.fold_rates: ax.plot(data.fold_rates, label="Folds", color="#f73b23", linewidth=1.5)

    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper center", ncol=6, bbox_to_anchor=(0.5, -0.1))

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def plot_ppo_metrics(data: Data, save_path: str):
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(15, 12), sharex=True)

    fig.suptitle("PPO Training Metrics", fontsize=16, fontweight="bold")
    
    # Actor Loss
    ax1.set_ylabel("Actor Loss")
    if data.actor_losses:
        ax1.plot(data.actor_losses, label="Actor Loss", color="#ff7f0e", linewidth=1.5)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right")

    # Critic Loss
    ax2.set_ylabel("Critic Loss")
    if data.critic_losses:
        ax2.plot(data.critic_losses, label="Critic Loss", color="#9467bd", linewidth=1.5)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right")
    
    # Entropy
    ax3.set_xlabel("PPO Update")
    ax3.set_ylabel("Entropy")
    if data.entropies:
        ax3.plot(data.entropies, label="Entropy", color="#17becf", linewidth=1.5)
    ax3.grid(True, alpha=0.25)
    ax3.legend(loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def plot_rewards(data: Data, save_path: str):
    fig, ax = plt.subplots(figsize=(15, 6))

    fig.suptitle("Rewards Over Time", fontsize=16, fontweight="bold")
    ax.set_xlabel("Update")
    ax.set_ylabel("Reward")

    if data.reward_avgs:
        ax.plot(data.reward_avgs, label="Reward (avg)", color="#2ca02c", linewidth=1.5)
    
    # Optional: plot raw rewards if they aren't too dense, or a moving average
    # if data.rewards:
    #     ax.plot(data.rewards, label="Raw Reward", color="#98df8a", alpha=0.3, linewidth=0.5)

    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1))

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def plot_win_rates(data: Data, save_path: str):
    fig, ax = plt.subplots(figsize=(15, 6))

    fig.suptitle("Win Rates Over Time", fontsize=16, fontweight="bold")
    ax.set_xlabel("Update")
    ax.set_ylabel("Win Rate")

    if data.game_win_rates:
        ax.plot(data.game_win_rates, label="Game Win Rate", color="#d6d330", linewidth=1.5)
    if data.hand_win_rates:
        ax.plot(data.hand_win_rates, label="Hand Win Rate", color="#978b1c", linewidth=1.5)

    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.1))

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def plot_training_progress_wins_losses_absolute(data: Data, save_path):
    fig, ax = plt.subplots(figsize=(15, 6))

    fig.suptitle("Training Progress Wins/Losses", fontsize=16, fontweight="bold")
    ax.set_title("Score / Reward")
    ax.set_xlabel("Update")
    ax.set_ylabel("Score / Reward")

    if data.hand_win_loss_absolute is not None:
        ax.plot(data.hand_win_loss_absolute, label="Hand-Win/Loss-Rate", color="#2a6fdb", linewidth=1)
    if data.game_win_loss_absolute is not None:
        ax.plot(data.game_win_loss_absolute, label="Game-Win/Loss-Rate", color="#2ad5db", linewidth=1)

    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    plt.close(fig)
    
def plot_training_progress_action_strengths(data: Data, save_path: str = "logs/training_progress_action_strengths.png"):
    """
    action_strengths: dict[action_index -> list[hand_strength_values]]
    Produces normalized stacked bar chart (percentages per strength bin) for each action.
    """
    labels = ["Check", "Call", "Bet 33", "Bet 50", "Bet 66", "Bet 100", "Raise 2x", "Raise 3x", "Raise 5x", "All-In", "Fold"]
    colors = ["#1f77b4", "#ff7f0e", "#9467bd", "#99d627", "#2ca02c", "#17becf", "#ff9896", "#c49c94", "#8c564b", "#d5e72e", "#f73b23"]
    
    all_counts = {}
    total_counts_per_bin = np.zeros(20)
    bin_centers = None
    
    for idx in range(11):
        strengths = np.array(data.action_strengths.get(idx, []), dtype=np.float32)
        counts, bin_edges = np.histogram(strengths, bins=20, range=(0.0, 1.0))
        all_counts[idx] = counts
        total_counts_per_bin += counts
        if bin_centers is None:
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
            
    fig, ax = plt.subplots(figsize=(12, 6))
    
    valid_bins = total_counts_per_bin > 0
    safe_totals = np.where(valid_bins, total_counts_per_bin, 1.0)
    
    bottoms = np.zeros(20)
    for idx in range(11):
        pcts = (all_counts[idx] / safe_totals) * 100.0
        pcts[~valid_bins] = 0.0
        
        ax.bar(bin_centers, pcts, width=0.04, bottom=bottoms, label=labels[idx], color=colors[idx], edgecolor="white", linewidth=0.5)
        bottoms += pcts
        
    ax.set_xlabel("Hand strength")
    ax.set_ylabel("Action Probability (%)")
    ax.set_title("Action Distribution by Hand Strength (All Time)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 100)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

def plot_training_progress_action_game_states(
    data: Data,
    save_path: str = "logs/training_progress_action_game_states.png",
):
    """
    action_state_strengths:
        dict[GameState or str -> dict[action_index -> list[hand_strength_values]]]

    Example shape:
        {
            "PREFLOP": {0: [...], 1: [...], 2: [...], 3: [...], 4: [...], 5: [...]},
            "FLOP":    {0: [...], 1: [...], 2: [...], 3: [...], 4: [...], 5: [...]},
            "TURN":    {0: [...], 1: [...], 2: [...], 3: [...], 4: [...], 5: [...]},
            "RIVER":   {0: [...], 1: [...], 2: [...], 3: [...], 4: [...], 5: [...]},
        }
    """
    labels = [
        "check",
        "call",
        "bet33",
        "bet50",
        "bet66",
        "bet100",
        "raise2x",
        "raise3x",
        "raise5x",
        "all_in",
        "fold",
    ]
    state_names = ["PREFLOP", "FLOP", "TURN", "RIVER"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
    axes = axes.flat

    for ax, state_name in zip(axes, state_names):
        state_data = data.action_state_strengths.get(state_name, {})

        for idx, label in enumerate(labels):
            strengths = np.array(state_data.get(idx, []), dtype=np.float32)
            if strengths.size == 0:
                continue

            counts, bin_edges = np.histogram(strengths, bins=20, range=(0.0, 1.0))
            centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
            ax.plot(centers, counts, marker="o", linewidth=1.5, label=label)

        ax.set_title(state_name)
        ax.set_xlabel("Hand strength")
        ax.set_ylabel("Count")
        ax.grid(alpha=0.25)

    handles, legend_labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, legend_labels, loc="upper center", ncol=6)

    fig.suptitle("Action counts by GameState and Hand Strength", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    

def write_csv(agent: Agent, data: Data, csv_path: str = "logs/single_metrics.csv"):
    os.makedirs("logs", exist_ok=True)
    csv_file = open(csv_path, "a", newline="")
    csv_writer = csv.writer(csv_file)
    if csv_file.tell() == 0:
        csv_writer.writerow(
            [
                "updates",
                "games",
                "loss_avg",
                "long_mem_loss",
                "short_mem_loss",
                "actor_loss",
                "critic_loss",
                "entropy",
                "pred",
                "target",
                "loss_before_backprop",
                "reward_avg",
                "q_mean",
                "q_max",
                "epsilon",
                "win_rate",
                "hand_win_rate",
                "check_rate",
                "call_rate",
                "bet33_rate",
                "bet50_rate",
                "bet66_rate",
                "bet100_rate",
                "raise2x_rate",
                "raise3x_rate",
                "raise5x_rate",
                "allin_rate",
                "fold_rate",
            ]
        )

    def safe_get(lst):
        return lst[-1] if lst else 0

    csv_writer.writerow([
        agent.total_steps,
        agent.n_games,
        safe_get(data.loss_avgs),
        safe_get(data.long_mem_losses),
        safe_get(data.short_mem_losses),
        safe_get(data.actor_losses),
        safe_get(data.critic_losses),
        safe_get(data.entropies),
        safe_get(data.preds),
        safe_get(data.targets),
        safe_get(data.losses_before_backprop),
        safe_get(data.reward_avgs),
        safe_get(data.q_means),
        safe_get(data.q_maxs),
        safe_get(data.eps_ests),
        safe_get(data.game_win_rates),
        safe_get(data.hand_win_rates),
        safe_get(data.check_rates),
        safe_get(data.call_rates),
        safe_get(data.bet_33_rates),
        safe_get(data.bet_50_rates),
        safe_get(data.bet_66_rates),
        safe_get(data.bet_100_rates),
        safe_get(data.raise_2x_rates),
        safe_get(data.raise_3x_rates),
        safe_get(data.raise_5x_rates),
        safe_get(data.all_in_rates),
        safe_get(data.fold_rates),
    ])

    csv_file.flush()

def plot_training_loss(data: Data, save_path: str):
    plot_ppo_metrics(data, save_path)

def plot_entropy(data: Data, save_path: str):
    pass # Replaced by plot_ppo_metrics

def plot_action_game_states_stacked(data: Data, save_path: str):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    state_names = ["PREFLOP", "FLOP", "TURN", "RIVER"]
    labels = ["Check", "Call", "Bet 33", "Bet 50", "Bet 66", "Bet 100", "Raise 2x", "Raise 3x", "Raise 5x", "All-In", "Fold"]
    colors = ["#1f77b4", "#ff7f0e", "#9467bd", "#99d627", "#2ca02c", "#17becf", "#ff9896", "#c49c94", "#8c564b", "#d5e72e", "#f73b23"]
    
    counts_by_action = {i: [] for i in range(11)}
    for s in state_names:
        state_counts = data.action_state_counts.get(s, {i: 0 for i in range(11)})
        total = sum(state_counts.values()) or 1
        for i in range(11):
            counts_by_action[i].append(state_counts[i] / total * 100)
            
    bottoms = np.zeros(4)
    for i in range(11):
        ax.bar(state_names, counts_by_action[i], bottom=bottoms, label=labels[i], color=colors[i])
        bottoms += np.array(counts_by_action[i])
        
    ax.set_ylabel("Action Percentage (%)")
    ax.set_title("Action Distribution per Gamestate")
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    fig.tight_layout()
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    plt.close(fig)

def plot_recent_action_game_states_stacked(data: Data, save_path: str):
    fig, ax = plt.subplots(figsize=(10, 6))
    
    state_names = ["PREFLOP", "FLOP", "TURN", "RIVER"]
    labels = ["Check", "Call", "Bet 33", "Bet 50", "Bet 66", "Bet 100", "Raise 2x", "Raise 3x", "Raise 5x", "All-In", "Fold"]
    colors = ["#1f77b4", "#ff7f0e", "#9467bd", "#99d627", "#2ca02c", "#17becf", "#ff9896", "#c49c94", "#8c564b", "#d5e72e", "#f73b23"]
    
    # Calculate counts from recent actions
    recent_counts = {s: {i: 0 for i in range(11)} for s in state_names}
    for item in data.recent_actions:
        state, act = item[0], item[1]
        if state in recent_counts:
            recent_counts[state][act] += 1
            
    counts_by_action = {i: [] for i in range(11)}
    for s in state_names:
        state_counts = recent_counts[s]
        total = sum(state_counts.values()) or 1
        for i in range(11):
            counts_by_action[i].append(state_counts[i] / total * 100)
            
    bottoms = np.zeros(4)
    for i in range(11):
        ax.bar(state_names, counts_by_action[i], bottom=bottoms, label=labels[i], color=colors[i])
        bottoms += np.array(counts_by_action[i])
        
    ax.set_ylabel("Action Percentage (%)")
    ax.set_title("Action Distribution per Gamestate (Recent 1000 Actions)")
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    fig.tight_layout()
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    plt.close(fig)

def plot_recent_action_strengths(data: Data, save_path: str = "logs/recent_action_strengths.png"):
    labels = ["Check", "Call", "Bet 33", "Bet 50", "Bet 66", "Bet 100", "Raise 2x", "Raise 3x", "Raise 5x", "All-In", "Fold"]
    colors = ["#1f77b4", "#ff7f0e", "#9467bd", "#99d627", "#2ca02c", "#17becf", "#ff9896", "#c49c94", "#8c564b", "#d5e72e", "#f73b23"]
    
    # Extract recent actions
    recent_strengths = {i: [] for i in range(11)}
    for state_name, act, hand_strength in data.recent_actions:
        recent_strengths[act].append(hand_strength)
        
    all_counts = {}
    total_counts_per_bin = np.zeros(20)
    bin_centers = None
    
    for idx in range(11):
        strengths = np.array(recent_strengths[idx], dtype=np.float32)
        counts, bin_edges = np.histogram(strengths, bins=20, range=(0.0, 1.0))
        all_counts[idx] = counts
        total_counts_per_bin += counts
        if bin_centers is None:
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
            
    fig, ax = plt.subplots(figsize=(12, 6))
    
    valid_bins = total_counts_per_bin > 0
    safe_totals = np.where(valid_bins, total_counts_per_bin, 1.0)
    
    bottoms = np.zeros(20)
    for idx in range(11):
        pcts = (all_counts[idx] / safe_totals) * 100.0
        pcts[~valid_bins] = 0.0
        
        ax.bar(bin_centers, pcts, width=0.04, bottom=bottoms, label=labels[idx], color=colors[idx], edgecolor="white", linewidth=0.5)
        bottoms += pcts
        
    ax.set_xlabel("Hand strength")
    ax.set_ylabel("Action Probability (%)")
    ax.set_title("Action Distribution by Hand Strength (Recent 1000 Actions)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 100)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

def plot_recent_metrics(data: Data, save_path_prefix: str):
    # Plot recent game and hand win rates
    fig, ax = plt.subplots(figsize=(10, 5))
    if data.recent_game_results and len(data.recent_game_results) > 10:
        rolling_games = np.convolve(data.recent_game_results, np.ones(10)/10, mode='valid')
        ax.plot(rolling_games, label="Game Win Rate (Recent)")
    if data.recent_hand_results and len(data.recent_hand_results) > 50:
        rolling_hands = np.convolve(data.recent_hand_results, np.ones(50)/50, mode='valid')
        ax.plot(rolling_hands, label="Hand Win Rate (Recent)")
    ax.set_title("Recent Win/Loss Rates")
    ax.legend()
    fig.savefig(f"logs/{save_path_prefix}recent_win_rates.png", dpi=150)
    plt.close(fig)
    
    # Plot recent loss and entropy
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    if data.actor_losses: axes[0].plot(list(data.actor_losses)[-100:], label="Actor")
    if data.critic_losses: axes[0].plot(list(data.critic_losses)[-100:], label="Critic")
    axes[0].set_title("Recent Losses")
    axes[0].legend()
    if data.entropies: axes[1].plot(list(data.entropies)[-100:], label="Entropy", color="purple")
    axes[1].set_title("Recent Entropy")
    axes[1].legend()
    fig.savefig(f"logs/{save_path_prefix}recent_losses_entropy.png", dpi=150)
    plt.close(fig)
    
    # Plot recent rewards
    fig, ax = plt.subplots(figsize=(10, 5))
    if data.rewards:
        ax.plot(list(data.rewards)[-100:], label="Raw Reward", alpha=0.3)
        if len(data.rewards) >= 10:
            rolling = np.convolve(list(data.rewards)[-100:], np.ones(10)/10, mode='valid')
            ax.plot(range(9, len(list(data.rewards)[-100:])), rolling, label="Smoothed")
    ax.set_title("Recent Rewards")
    ax.legend()
    fig.savefig(f"logs/{save_path_prefix}recent_rewards.png", dpi=150)
    plt.close(fig)