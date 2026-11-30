"""Command-line entry point for training and evaluating the SAC skill chain."""

import argparse
import logging
from pathlib import Path

from .checkpoints import SKILLS


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be at least 0")
    return number


def positive_float(value):
    number = float(value)
    if not 0 < number < float("inf"):
        raise argparse.ArgumentTypeError("must be a positive, finite number")
    return number


def main():
    parser = argparse.ArgumentParser(
        prog="python -m hrl",
        description="Train and evaluate the Panda Lift SAC skill chain.",
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, default=Path("runs/lift"),
                        help="checkpoint directory (default: runs/lift)")
    common.add_argument("--seeds", type=nonnegative_int, nargs="+", default=[42],
                        help="training seed or seeds (default: 42)")
    common.add_argument("--device", default="auto", help="PyTorch device (default: auto)")

    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", parents=[common], help="train the skill chain")
    train.add_argument("--start-from", choices=SKILLS, default="reach")
    train.add_argument("--through", choices=SKILLS, default="lift", help="last skill to train")
    train.add_argument("--steps", type=positive_int, default=300_000,
                       help="maximum number of training steps per skill (default: 300000)")
    train.add_argument("--pool-episodes", type=nonnegative_int, default=500,
                       help="episodes to collect per handoff (default: 500, 0 skips collection for one stage)")
    train.add_argument("--pool-envs", type=positive_int, default=4,
                       help="vector environments for pool collection (default: 4)")

    evaluate = commands.add_parser("evaluate", parents=[common], help="evaluate the trained skill chain")
    evaluate.add_argument("--episodes", type=positive_int, default=30, help="trials per seed (default: 30)")
    evaluate.add_argument("--max-steps", type=positive_int, default=600, help="step limit per trial (default: 600)")
    evaluate.add_argument("--lift-height", type=positive_float, default=0.10,
                          help="height above the Grasp handoff in metres (default: 0.10)")
    args = parser.parse_args()

    try:
        if args.command == "train":
            from .chain import train_chain

            logging.getLogger("robosuite_logs").setLevel(logging.WARNING)
            for seed in args.seeds:
                print(f"Training seed {seed}")
                train_chain(
                    args.out, seed=seed, start_from=args.start_from,
                    through=args.through, steps=args.steps, pool_episodes=args.pool_episodes,
                    pool_envs=args.pool_envs, device=args.device,
                )
        else:
            from .rollout import evaluate_chain

            logging.getLogger("robosuite_logs").setLevel(logging.WARNING)
            for seed in args.seeds:
                evaluate_chain(
                    args.out, seed=seed, episodes=args.episodes,
                    max_steps=args.max_steps, lift_height=args.lift_height, device=args.device,
                )
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        parser.exit(1, f"hrl: {exc}\n")


if __name__ == "__main__":
    main()
