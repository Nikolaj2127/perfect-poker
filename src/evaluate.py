"""Measure how often the trained agent wins a three-player sit-and-go.

Each game starts with 500 chips per player and rising blinds, and ends when
the agent has all the chips (a win) or none (a loss). Both opponents play one
fixed profile. With three players, a player with no edge wins about 1 game in 3.

    python -m src.evaluate --games 500
"""
import argparse
import os
import random
import sys

import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.classes.game.game_status import GameStatus  # noqa: E402
from src.ml_training.env import ACTION_SIZE, PokerEnv  # noqa: E402
from src.ml_training.ppo_model import PokerActorCritic  # noqa: E402

PROFILES = ["random", "heuristic_gto", "recent_tight", "recent_loose"]


def load_model(path: str) -> PokerActorCritic:
    model = PokerActorCritic(numeric_dim=17, num_cards=7, action_dim=ACTION_SIZE, hidden_dim=256)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model


def fix_opponents(env: PokerEnv, profile: str) -> None:
    """Make every opponent play `profile`, now and after each reset."""

    def assign(players):
        for i, player in enumerate(players):
            player.profile = "hero" if i == 0 else profile

    env.game.opponent_manager.assign_profiles = assign
    assign(env.game.players)


def play_game(env: PokerEnv, hero) -> bool:
    obs, _ = env.reset()
    h = torch.zeros(1, 1, 256)
    while True:
        action, h = hero(obs, h)
        obs, _, done, _, info = env.step(action)
        if done:
            return info.get("status") == GameStatus.GAME_WON


def model_hero(model: PokerActorCritic):
    def act(obs, h):
        state = torch.tensor(obs["observation"]).view(1, 1, -1)
        legal = torch.tensor(obs["action_mask"], dtype=torch.bool)
        with torch.no_grad():
            logits, _, h = model(state, h)
        logits = logits.view(-1).masked_fill(~legal, -1e9)
        return int(torch.argmax(logits)), h

    return act


def random_hero(obs, h):
    legal = np.flatnonzero(obs["action_mask"])
    return int(random.choice(legal)), h


def win_rate(hero, profile: str, games: int) -> float:
    env = PokerEnv()
    fix_opponents(env, profile)
    return sum(play_game(env, hero) for _ in range(games)) / games


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--games", type=int, default=300, help="games per opponent profile")
    parser.add_argument("--model", default=os.path.join("model", "ppo_model.pth"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    agent = model_hero(load_model(args.model))

    print(f"Win rate over {args.games} games per row (no edge = 33%)\n")
    print(f"{'Opponents':<16}{'PPO agent':>12}{'Random player':>16}")
    for profile in PROFILES:
        agent_rate = win_rate(agent, profile, args.games)
        baseline = win_rate(random_hero, profile, args.games)
        print(f"{profile:<16}{agent_rate:>11.0%}{baseline:>16.0%}")


if __name__ == "__main__":
    main()
