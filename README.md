# Perfect Poker

A reinforcement-learning agent for three-player No-Limit Texas Hold'em tournaments, written from scratch in Python and PyTorch: the poker engine, the Gymnasium environment, a PPO trainer with a recurrent policy, a league of opponents, and a Pygame table to play against it.

![The Pygame table](docs/table.png)

## Results

The included model (`model/ppo_model.pth`) against each opponent type, 500 three-player sit-and-gos per row. With three players, a player with no edge wins about 1 game in 3.

| Opponents | PPO agent wins | Random player wins |
| --- | ---: | ---: |
| Random | 46% | 31% |
| Earlier version of the agent, playing tight | 30% | 20% |
| Earlier version of the agent, playing loose | 32% | 24% |
| Scripted heuristic | 74% | 68% |

The agent clearly beats random play and wins 6 to 15 points more often than a random player in every line-up. Against copies of itself it is roughly even, as expected. The scripted heuristic is weak: even random play beats it two games in three. At 500 games a row, each rate is accurate to about ±4 points (95% interval).

Reproduce with `python -m src.evaluate --games 500`.

## How it works

- **Game engine** (`src/classes/new_game_step_based.py`): a step-based Hold'em engine with blinds that rise every five hands, side pots, showdowns and hand evaluation. One call to `step` applies one action, so the same engine drives training, evaluation and the UI.
- **Environment** (`src/ml_training/env.py`): a Gymnasium environment. The agent sees its cards, the board and 17 numeric features (its stack, the amount to call, the pot, every bet, player flags, the betting round and hand strength) and chooses from 11 actions: check, call, four bet sizes, three raise sizes, all-in and fold. A mask removes illegal actions.
- **Model** (`src/ml_training/ppo_model.py`): card embeddings and a feature network feed a GRU, which carries memory across the decisions in a hand. Separate actor and critic heads sit on top.
- **Training** (`src/ml_training/agent_parallel.py`, `rollout_buffer.py`): on-policy PPO with a rollout buffer, generalized advantage estimation, clipped updates and an entropy bonus, over many tables played side by side.
- **Opponents** (`src/ml_training/opponents.py`): each seat draws a profile: the current agent, a saved earlier version, either of those biased to play tight or loose, a scripted heuristic, or random play. Mixing them keeps the agent from overfitting to one style.
- **Reward** (`src/ml_training/icm.py`): the change in tournament equity under the Independent Chip Model, plus a bonus for winning the game and a penalty for busting out.

## Setup

Python 3.10 or newer.

```sh
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```sh
python -m src.main play                         # play against the agent
python -m src.main train                        # train on 16 tables at once
python -m src.main train --mode ui              # watch one training table
python -m src.evaluate --games 500              # measure win rates
```

Training writes plots and metrics to `logs/`, the latest model to `model/ppo_model.pth` and snapshots for the league to `model/old_models/`.

## Tests

```sh
pip install -r requirements-dev.txt
python -m pytest
```

The tests cover the engine: blinds, positions, betting, side pots, showdowns, rewards and the step loop.

## Project layout

```
src/
  classes/       game engine: cards, players, game state, hand evaluator
  ml_training/   environment, model, PPO trainer, rollout buffer, opponents, ICM
  ui/            Pygame table
  evaluate.py    win-rate evaluation
  main.py        command-line entry point
tests/           engine tests
scripts/         draws the card images in assets/
model/           trained model
```

The card images are drawn by `scripts/make_card_images.py`. The deck uses four colours: green clubs, black spades, blue hearts and red diamonds.
