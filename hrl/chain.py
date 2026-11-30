"""Train Reach, Grasp, and Lift in order using policy-collected reset pools."""

import copy
import os
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import VecNormalize

from .callbacks import LiftHeightCurriculumCallback
from .checkpoints import SKILLS, checkpoint_pair, skill_directory
from .training import train_skill
from .vecenv import collect_success_states, make_skill_vecenv


# Settings from the full-chain training cell in confirmation run2 copy.ipynb.
SAC_SETTINGS = {
    "reach": dict(learning_starts=5_000, tau=0.005, ent_coef="auto", use_pink_noise=False),
    "grasp": dict(learning_starts=5_000, tau=0.002, ent_coef="auto_0.1", use_pink_noise=True, n_consecutive=1),
    "lift": dict(learning_starts=1_000, tau=0.002, ent_coef="0.01", use_pink_noise=False),
}
LIFT_HEIGHT_SCHEDULE = [(0.80, 0.05), (0.80, 0.10), (0.80, 0.15)]


def _make_env(pool, skill, *, return_inner=False):
    return make_skill_vecenv(
        pool, skill,
        horizon=200,
        dist_thr=0.04,
        grasp_align_dist=0.025 if skill == "grasp" else 0.035,
        reset_mode="random" if skill == "reach" else "pool",
        pool_reset_prob=0.0 if skill == "reach" else 1.0,
        return_inner=return_inner,
    )


def _collect_pool(model, vec_env, skill, directory, episodes, n_envs):
    next_skill = SKILLS[SKILLS.index(skill) + 1]
    pool = collect_success_states(
        model=model,
        vec_env=vec_env,
        skill_label=f"{skill} → {next_skill}",
        n_episodes=episodes,
        n_envs=n_envs,
    )
    path = directory / f"{skill}_success_pool.npy"
    # Publish a complete array so an interrupted write cannot leave a partial pool.
    with NamedTemporaryFile(dir=directory, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            np.save(temp, pool)
            temp.close()
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)
    print(f"Saved {len(pool)} success states to {path}")
    return pool


def _load_pool(out_dir, seed, skill_index, episodes, n_envs, device):
    skill = SKILLS[skill_index]
    directory = skill_directory(out_dir, skill, seed)
    path = directory / f"{skill}_success_pool.npy"
    if path.is_file():
        pool = np.load(path, allow_pickle=False)
        print(f"Loaded {len(pool)} success states from {path}")
        return pool

    if episodes == 0:
        raise FileNotFoundError(f"Missing {path}. Set --pool-episodes above 0 to collect it.")
    model_path, normalize_path = checkpoint_pair(directory, skill, prefer_best=False)
    previous_pool = (
        _load_pool(out_dir, seed, skill_index - 1, episodes, n_envs, device)
        if skill_index > 0 else None
    )
    print(f"Collecting missing {skill} success pool from {model_path}")
    with ExitStack() as stack:
        base_env = _make_env(previous_pool, skill)
        stack.callback(base_env.close)
        normalized_env = VecNormalize.load(normalize_path, base_env.venv)
        model = SAC.load(model_path, env=normalized_env, device=device)
        return _collect_pool(model, normalized_env, skill, directory, episodes, n_envs)


def train_chain(
    out_dir,
    *,
    seed=42,
    start_from="reach",
    through="lift",
    steps=300_000,
    pool_episodes=500,
    pool_envs=4,
    device="auto",
):
    start = SKILLS.index(start_from)
    stop = SKILLS.index(through)
    if start > stop:
        raise ValueError("--through must be at or after --start-from")
    if pool_episodes == 0 and start != stop:
        raise ValueError("Training multiple skills requires --pool-episodes above 0")

    out_dir = Path(out_dir)
    set_random_seed(seed)
    pool = (
        _load_pool(out_dir, seed, start - 1, pool_episodes, pool_envs, device)
        if start > 0 else None
    )

    for skill in SKILLS[start:stop + 1]:
        with ExitStack() as stack:
            train_env, inner_envs = _make_env(pool, skill, return_inner=True)
            stack.callback(train_env.close)
            eval_env = _make_env(pool, skill)
            stack.callback(eval_env.close)
            if skill == "reach":
                eval_env.obs_rms = copy.deepcopy(train_env.obs_rms)
                eval_env.training = False
                eval_env.norm_reward = False

            extra_callbacks = []
            if skill == "lift":
                extra_callbacks.append(LiftHeightCurriculumCallback(
                    inner_envs=inner_envs,
                    eval_env=eval_env,
                    height_schedule=LIFT_HEIGHT_SCHEDULE,
                    check_freq=5000,
                    flush_buffer_on_advance=True,
                ))
            model = train_skill(
                skill, train_env, eval_env, total_steps=steps,
                out_dir=out_dir, seed=seed, device=device,
                algo="SAC", buffer_size=100_000, target_success=0.95,
                extra_callbacks=extra_callbacks, **SAC_SETTINGS[skill],
            )
            if skill != "lift" and pool_episodes:
                directory = skill_directory(out_dir, skill, seed)
                pool = _collect_pool(
                    model, train_env, skill, directory, pool_episodes, pool_envs,
                )
