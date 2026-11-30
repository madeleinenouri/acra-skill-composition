"""Vectorized skill environments and policy success-state collection."""

import copy

import numpy as np
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from tqdm.auto import tqdm

from .envs import RobosuiteSkillEnv


def _unwrap_to_skill_env(env):
    """Unwrap Monitor/TimeLimit/etc to get the underlying RobosuiteSkillEnv."""
    while hasattr(env, "env"):
        env = env.env
    return env


def make_skill_vecenv(
    reset_pool:                 np.ndarray | None,
    skill:                      str,
    horizon:                    int,
    dist_thr:                   float,
    reset_mode:                 str   = "pool",
    pool_reset_prob:            float = 1.0,
    disable_rotation_for_skills:bool  = False,
    grasp_align_dist:           float = 0.035,
    norm_reward:                bool  = False,
    return_inner:               bool  = False,
):
    inner_envs = []

    def _ctor():
        env = RobosuiteSkillEnv(
            reset_pool=reset_pool,
            skill=skill,
            horizon=horizon,
            dist_thr=dist_thr,
            reset_mode=reset_mode,
            pool_reset_prob=pool_reset_prob,
            disable_rotation_for_skills=disable_rotation_for_skills,
            grasp_align_dist=grasp_align_dist,
            train_mode=True,
        )
        inner_envs.append(env)
        env = Monitor(env)
        return env

    venv = DummyVecEnv([_ctor])
    venv = VecNormalize(
        venv,
        norm_obs=True,
        norm_reward=norm_reward,
        clip_obs=20.0,
        gamma=0.99,
    )
    if return_inner:
        return venv, inner_envs
    return venv


def collect_success_states(
    model,
    vec_env,
    skill_label:  str  = "skill",
    n_episodes:   int  = 300,
    n_envs:       int  = 1,
    verbose:      bool = True,
) -> np.ndarray:

    if n_envs > 1:
        inner0       = _unwrap_to_skill_env(vec_env.venv.envs[0])
        skill        = inner0.skill
        horizon      = inner0.horizon
        dist_thr     = inner0.dist_thr
        reset_pool   = inner0.reset_pool
        pool_reset_prob = inner0.pool_reset_prob
        reset_mode   = inner0.reset_mode

        def _ctor():
            env = RobosuiteSkillEnv(
                reset_pool=reset_pool,
                skill=skill, horizon=horizon, dist_thr=dist_thr,
                reset_mode=reset_mode, pool_reset_prob=pool_reset_prob,
                train_mode=True,
            )
            return Monitor(env)

        raw_venv  = DummyVecEnv([_ctor] * n_envs)
        coll_venv = VecNormalize(raw_venv, norm_obs=True, norm_reward=False,
                                  clip_obs=20.0, gamma=0.99)
        coll_venv.obs_rms   = copy.deepcopy(vec_env.obs_rms)
        coll_venv.ret_rms   = copy.deepcopy(vec_env.ret_rms)
        coll_venv.training  = False
        coll_venv.norm_reward = False
        collect_env = coll_venv
        owns_env    = True
    else:
        collect_env = vec_env
        owns_env    = False

    old_training  = collect_env.training
    old_norm_rwd  = collect_env.norm_reward
    collect_env.training    = False
    collect_env.norm_reward = False

    inner_envs = [_unwrap_to_skill_env(env) for env in collect_env.venv.envs]
    success_states = []
    try:
        obs = collect_env.reset()
        ep = 0
        with tqdm(total=n_episodes, desc=f"collect {skill_label}",
                  unit="ep", dynamic_ncols=True) as progress:
            while ep < n_episodes:
                action, _ = model.predict(obs, deterministic=True)
                # DummyVecEnv automatically resets finished episodes during step.
                cached_states = [
                    env.sim.get_state().flatten().astype(np.float32) for env in inner_envs
                ]
                obs, _, dones, infos = collect_env.step(action)
                for i, done in enumerate(dones):
                    if done:
                        ep += 1
                        if infos[i].get("is_success", False):
                            success_states.append(cached_states[i])
                        progress.update(1)
                        progress.set_postfix(successes=len(success_states), ep=ep)
                        if ep >= n_episodes:
                            break
    finally:
        collect_env.training = old_training
        collect_env.norm_reward = old_norm_rwd
        if owns_env:
            collect_env.close()

    if len(success_states) == 0:
        raise RuntimeError(
            f"collect_success_states ({skill_label}): zero successes in "
            f"{n_episodes} episodes."
        )

    pool = np.stack(success_states, axis=0)

    if verbose:
        print(f"  [{skill_label}] success pool: {pool.shape[0]} states from {n_episodes} episodes")

    return pool


def evaluate_skill_success(model, vec_env, n_eval_episodes=30, deterministic=True):
    old_training   = vec_env.training
    old_norm_rwd   = vec_env.norm_reward
    vec_env.training    = False
    vec_env.norm_reward = False

    successes = 0
    ep  = 0
    obs = vec_env.reset()

    while ep < n_eval_episodes:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, _, dones, infos = vec_env.step(action)
        for i, done in enumerate(dones):
            if done:
                successes += int(bool(infos[i].get("is_success", False)))
                ep += 1
                if ep >= n_eval_episodes:
                    break

    vec_env.training    = old_training
    vec_env.norm_reward = old_norm_rwd
    return successes / n_eval_episodes
