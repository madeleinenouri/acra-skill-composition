"""Load trained policies and evaluate the chain in one simulation."""

from contextlib import closing
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.utils import check_for_correct_spaces, set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from .checkpoints import SKILLS, checkpoint_pair, skill_directory
from .envs import RobosuiteSkillEnv


class _PolicySpaces(gym.Env):
    """Supply the Gym spaces VecNormalize needs when loading its statistics."""

    def __init__(self, model):
        self.observation_space = model.observation_space
        self.action_space = model.action_space


def _load_skill(out_dir, skill, seed, device, env):
    directory = skill_directory(out_dir, skill, seed)
    model_path, normalizer_path = checkpoint_pair(directory, skill, prefer_best=True)
    model = SAC.load(model_path, device=device)
    check_for_correct_spaces(env, model.observation_space, model.action_space)
    with closing(DummyVecEnv([lambda: _PolicySpaces(model)])) as dummy_env:
        normalizer = VecNormalize.load(normalizer_path, dummy_env)
        normalizer.training = False
        normalizer.norm_reward = False
    print(f"Loaded {model_path}")
    return model, normalizer


def _enter_skill(env, skill):
    env.skill = skill
    if skill == "grasp":
        env._grasp_aligned = False
    elif skill == "lift":
        cube_z = env._cube_z()
        env._cube_z0 = cube_z
        env._cube_z_max = cube_z
        env._prev_cube_z = cube_z
        env._prev_grip_z = float(env.sim.data.site_xpos[env._grip_site_id][2])
        env._lift_goal = None


def run_chain_episode(env, policies, max_steps):
    """Run one trial and return the first incomplete skill, or None on success."""
    phase_limits = (200, 160, 250)
    success_checks = (
        lambda info: info["dist"] < 0.04,
        lambda info: info["is_success"],
        lambda info: info["prog"] >= 0.98,
    )
    index = phase_steps = 0
    completed = set()
    _enter_skill(env, SKILLS[index])
    obs, _ = env.reset()

    for _ in range(max_steps):
        skill = SKILLS[index]
        model, normalizer = policies[skill]
        action, _ = model.predict(normalizer.normalize_obs(obs), deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        phase_steps += 1

        if success_checks[index](info):
            completed.add(skill)
            index += 1
            if index == len(SKILLS):
                return None
            phase_steps = 0
            _enter_skill(env, SKILLS[index])
        elif phase_steps >= phase_limits[index]:
            phase_steps = 0
            # Retry Lift in place if the cube is still raised. Otherwise return to Reach.
            if skill == "grasp" or (skill == "lift" and env._cube_z() < env._cube_z0 + 0.01):
                index = 0
                _enter_skill(env, SKILLS[index])

        if terminated or truncated:
            break

    return next(skill for skill in SKILLS if skill not in completed)


def evaluate_chain(out_dir, *, seed=42, episodes=30, max_steps=600,
                   lift_height=0.10, device="auto"):
    """Report full-chain success and the number of trials ending at each stage."""
    set_random_seed(seed)
    env = RobosuiteSkillEnv(
        reset_pool=None, skill="reach",
        horizon=max_steps, dist_thr=0.04, train_mode=True,
        reset_mode="random", pool_reset_prob=0.0, terminate_on_success=False,
    )
    env.lift_height = lift_height
    failures = dict.fromkeys(SKILLS, 0)
    with closing(env):
        policies = {
            skill: _load_skill(Path(out_dir), skill, seed, device, env)
            for skill in SKILLS
        }
        for episode in range(1, episodes + 1):
            failed_at = run_chain_episode(env, policies, max_steps)
            if failed_at is not None:
                failures[failed_at] += 1
            outcome = "success" if failed_at is None else f"failed at {failed_at}"
            print(f"Trial {episode}/{episodes}  {outcome}")

    successes = episodes - sum(failures.values())
    print(f"Seed {seed}  chain success {successes}/{episodes} ({successes / episodes:.1%})")
    print("Failures by skill  " + ", ".join(f"{skill} {count}" for skill, count in failures.items()))
    return successes, failures
