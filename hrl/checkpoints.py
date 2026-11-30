"""Paths shared by notebook checkpoints, training, and rollout."""

from pathlib import Path


SKILLS = ("reach", "grasp", "lift")


def skill_directory(out_dir: Path, skill: str, seed: int) -> Path:
    return out_dir / skill / f"seed_{seed}"


def checkpoint_pair(directory: Path, skill: str, *, prefer_best: bool):
    best = (directory / f"best_{skill}.zip", directory / f"best_{skill}_vn.pkl")
    final = (directory / f"sac_{skill}.zip", directory / f"vecnormalize_{skill}.pkl")
    pairs = (best, final) if prefer_best else (final, best)
    for model, normalizer in pairs:
        if model.is_file() and normalizer.is_file():
            return model, normalizer
    raise FileNotFoundError(
        f"No complete {skill} model and VecNormalize pair in {directory}. "
        f"Expected {best[0].name} with {best[1].name} or "
        f"{final[0].name} with {final[1].name}."
    )
