"""Build and train Stable-Baselines3 skill policies."""

import os

import numpy as np
import torch
from stable_baselines3 import DDPG, PPO, SAC, TD3
from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import VecNormalize

from .callbacks import PeriodicDebugCallback, StopTrainingOnSuccessRate, SyncNormCallback
from .sac import PinkActionNoise, apply_grad_clip_to_sac


def make_model(
    algo:            str,
    vec_env_train,
    lr:              float = 1e-4,
    batch_size:      int   = 256,
    buffer_size:     int   = 300_000,
    learning_starts: int   = 10_000,
    gamma:           float = 0.99,
    tau:             float = 0.002,
    gradient_steps:  int   = 1,
    ent_coef               = "0.1",
    seed:            int   = 42,
    use_pink_noise:  bool  = True,
    *,
    out_dir,
    device="auto",
    **kwargs,
):
    algo = algo.upper()

    if algo == "SAC":
        n_actions = vec_env_train.action_space.shape[0]
        if use_pink_noise:
            noise = PinkActionNoise(
                mean=np.zeros(n_actions),
                sigma=0.1 * np.ones(n_actions),
                seq_len=200,      # match your horizon
                exponent=1.0,     # 1.0 = pink, 2.0 = red/brown
            )
        else:
            noise = None
        model = SAC(
            "MlpPolicy", vec_env_train,
            learning_rate=lr, batch_size=batch_size,
            buffer_size=buffer_size, learning_starts=learning_starts,
            gamma=gamma, tau=tau, gradient_steps=gradient_steps,
            ent_coef=ent_coef, train_freq=(1, "step"),
            action_noise=noise,
            verbose=1, seed=seed, device=device,
            tensorboard_log=os.path.join(out_dir, "tb"),
            **kwargs,
        )
        apply_grad_clip_to_sac(model, max_norm=0.5)
        return model

    elif algo == "TD3":
        n_actions    = vec_env_train.action_space.shape[0]
        action_noise = NormalActionNoise(
            mean=np.zeros(n_actions),
            sigma=0.1 * np.ones(n_actions),
        )
        return TD3(
            "MlpPolicy", vec_env_train,
            learning_rate=lr, batch_size=batch_size,
            buffer_size=buffer_size, learning_starts=learning_starts,
            gamma=gamma, tau=tau, gradient_steps=gradient_steps,
            action_noise=action_noise,
            policy_delay=2,
            target_policy_noise=0.2,
            target_noise_clip=0.5,
            train_freq=(1, "step"),
            verbose=1, seed=seed, device=device,
            tensorboard_log=os.path.join(out_dir, "tb"),
            **kwargs,
        )

    elif algo == "DDPG":
        n_actions    = vec_env_train.action_space.shape[0]
        action_noise = NormalActionNoise(
            mean=np.zeros(n_actions),
            sigma=0.1 * np.ones(n_actions),
        )
        return DDPG(
            "MlpPolicy", vec_env_train,
            learning_rate=lr, batch_size=batch_size,
            buffer_size=buffer_size, learning_starts=learning_starts,
            gamma=gamma, tau=tau, gradient_steps=gradient_steps,
            action_noise=action_noise, train_freq=(1, "step"),
            verbose=1, seed=seed, device=device,
            tensorboard_log=os.path.join(out_dir, "tb"),
            **kwargs,
        )

    elif algo == "PPO":
        return PPO(
            "MlpPolicy", vec_env_train,
            learning_rate=lr, n_steps=2048,
            batch_size=min(64, batch_size), n_epochs=10,
            gamma=gamma, gae_lambda=0.95, clip_range=0.2,
            ent_coef=0.01, vf_coef=0.5, max_grad_norm=0.5,
            verbose=1, seed=seed, device=device,
            tensorboard_log=os.path.join(out_dir, "tb"),
            **kwargs,
        )

    else:
        raise ValueError(f"Unknown algorithm '{algo}'. Choose from: SAC, TD3, DDPG, PPO")


def train_skill(
    skill_name:      str,
    vec_env_train,
    vec_env_eval,
    total_steps:     int,
    algo:            str   = "SAC",
    resume_path:     str   = None,
    resume_vn_path:  str   = None,
    reset_num_timesteps: bool = None,
    ckpt_every:      int   = 5000,
    lr:              float = 1e-4,
    batch_size:      int   = 256,
    buffer_size:     int   = 300_000,
    learning_starts: int   = 10_000,
    gamma:           float = 0.99,
    tau:             float = 0.002,
    gradient_steps:  int   = 1,
    ent_coef               = "0.1",
    target_success  = 0.8,
    n_consecutive   = 3,
    extra_callbacks: list  = None,
    seed:            int   = None,
    *,
    out_dir,
    device="auto",
    **kwargs,
):
    if seed is not None:
        save_dir = os.path.join(out_dir, skill_name, f"seed_{seed}")
        tb_log_name = f"{skill_name}_seed{seed}"
        model_seed = seed
    else:
        save_dir = os.path.join(out_dir, skill_name)
        tb_log_name = skill_name
        model_seed = 42
    os.makedirs(save_dir, exist_ok=True)

    if resume_path is not None:
        if resume_vn_path is not None:
            from stable_baselines3.common.vec_env import VecNormalize
            vec_env_train = VecNormalize.load(resume_vn_path, vec_env_train.venv)
            vec_env_eval  = VecNormalize.load(resume_vn_path, vec_env_eval.venv)
            vec_env_eval.training = False
            vec_env_eval.norm_reward = False
            print(f"  ↳ Loaded VecNormalize from {resume_vn_path}")
        model = SAC.load(resume_path, env=vec_env_train, device=device,
                         tensorboard_log=os.path.join(out_dir, "tb"))
        try:
            model.ent_coef_tensor = torch.tensor(float(ent_coef), device=model.device)
        except (ValueError, TypeError):
            pass  # auto ent_coef → restored from checkpoint, nothing to set
        replay_path = os.path.join(save_dir, f"best_{skill_name}_replay_buffer.pkl")
        if os.path.exists(replay_path):
            model.load_replay_buffer(replay_path)
        apply_grad_clip_to_sac(model, max_norm=0.5)
        print(f"  ↳ Resumed from {resume_path}")
    else:
        model = make_model(
            algo=algo, vec_env_train=vec_env_train,
            lr=lr, batch_size=batch_size, buffer_size=buffer_size,
            learning_starts=learning_starts, gamma=gamma, tau=tau,
            gradient_steps=gradient_steps, ent_coef=ent_coef,
            seed=model_seed,
            out_dir=out_dir, device=device,
            **kwargs,
        )
    cbs = [
        CheckpointCallback(
            save_freq=ckpt_every,
            save_path=save_dir,
            name_prefix=f"{algo.lower()}_{skill_name}",
            save_vecnormalize=True,
                ),
        PeriodicDebugCallback(eval_env=vec_env_eval, eval_freq=5000, n_eval_episodes=30),
        StopTrainingOnSuccessRate(
            eval_env=vec_env_eval, eval_freq=5000, n_eval_episodes=30,
            save_dir=save_dir, skill_name=skill_name,
            target_success=target_success, n_consecutive=n_consecutive,
        ),
        SyncNormCallback(train_env=vec_env_train, eval_env=vec_env_eval, sync_freq=1000),
    ]

    # ReplayBufferCheckpointCallback(
    #         save_freq=ckpt_every,
    #         save_path=save_dir,
    #         name_prefix=f"{algo.lower()}_{skill_name}",
    #         verbose=1,
    #     )
    if extra_callbacks:
        cbs.extend(extra_callbacks)
    callback = CallbackList(cbs)
    print(f"\n=== Training skill: {skill_name} ({algo}) for {total_steps} steps ===")
    reset_ts = reset_num_timesteps if reset_num_timesteps is not None else (resume_path is None)
    model.learn(total_timesteps=total_steps, callback=callback,
                reset_num_timesteps=reset_ts, progress_bar=False,
                tb_log_name=tb_log_name)
    # flush TB so final scalars are not lost
    for fmt in getattr(model.logger, "output_formats", []):
        if hasattr(fmt, "writer"):
            fmt.writer.flush()
    model_path = os.path.join(save_dir, f"{algo.lower()}_{skill_name}.zip")
    vn_path    = os.path.join(save_dir, f"vecnormalize_{skill_name}.pkl")
    model.save(model_path)
    vec_env_train.save(vn_path)
    if hasattr(model, "save_replay_buffer"):
        replay_path = os.path.join(save_dir, f"replay_buffer_{skill_name}.pkl")
        model.save_replay_buffer(replay_path)
        print("saved:", replay_path)
    print("saved:", model_path)
    print("saved:", vn_path)
    return model
