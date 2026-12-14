"""Command-line entry point: play against the agent, or train it.

    python -m src.main play
    python -m src.main train --mode parallel --tables 16
"""
import argparse
import logging
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def train_entrypoint(train_mode: str, tables: int, debug: bool) -> None:
    from src.classes.data import Data
    from src.ml_training.helper import clear_logs, plot_data

    clear_logs()
    plot_data(Data())  # start with empty plots so the view updates at once

    if train_mode in ("ui", "cli"):
        from src.ml_training.trainer import train

        train(train_mode, debug)
    else:
        from src.ml_training.agent_parallel import train_parallel

        train_parallel(num_workers=tables, debug=debug)


def main() -> None:
    parser = argparse.ArgumentParser(description="Perfect Poker: a reinforcement-learning poker agent")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("play", help="play at a Pygame table against the trained agent")

    train = sub.add_parser("train", help="train the agent with PPO")
    train.add_argument("--mode", choices=["parallel", "cli", "ui"], default="parallel",
                       help="many tables at once, one headless table, or one table drawn in Pygame")
    train.add_argument("--tables", type=int, default=16,
                       help="tables played side by side in parallel mode")
    train.add_argument("--debug", action="store_true", help="log every game event")

    args = parser.parse_args()
    debug = getattr(args, "debug", False)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if debug:
        logging.getLogger("src.classes").setLevel(logging.DEBUG)

    if args.command == "play":
        from src.ui.poker_ui import run_ui

        run_ui()
    else:
        train_entrypoint(args.mode, args.tables, debug)


if __name__ == "__main__":
    main()
