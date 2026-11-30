"""Notebook callbacks for evaluation, checkpointing and curricula."""

import copy
import os

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from .vecenv import _unwrap_to_skill_env, evaluate_skill_success


class PeriodicDebugCallback(BaseCallback):
    def __init__(self, eval_env, eval_freq=5000, n_eval_episodes=30, verbose=1):
        super().__init__(verbose)
        self.eval_env        = eval_env
        self.eval_freq       = int(eval_freq)
        self.n_eval_episodes = int(n_eval_episodes)
        self._aux_buffer     = []
        self._reward_buffer  = []

    def _on_step(self):
        for info in self.locals.get("infos", []):
            self._aux_buffer.append(info)

        for r in self.locals.get("rewards", []):
            self._reward_buffer.append(float(r))

        if self.n_calls % self.eval_freq != 0:
            return True

        sr = evaluate_skill_success(self.model, self.eval_env, self.n_eval_episodes)
        print(f"[DEBUG EVAL] step={self.num_timesteps} success_rate={sr:.3f}")
        self.logger.record("debug/success_rate", sr)

        if self._reward_buffer:
            self.logger.record("debug/mean_reward", float(np.mean(self._reward_buffer)))
            self._reward_buffer.clear()

        if self._aux_buffer:
            keys = ["dist", "finger_dot", "approach_dot", "both_pads",
                    "any_contact", "tiny_lift", "aligned",
                    "grasp_hold_count", "close_settle_count",
                    "grasp_retry_count","prog", "close_prog", "cube_dz_step", "grip_dz_step",
                    "target_err", "cube_z", "z_goal"]
            for k in keys:
                vals = [i[k] for i in self._aux_buffer if k in i]
                if vals:
                    self.logger.record(f"debug/{k}", float(np.mean(vals)))
            self._aux_buffer.clear()

        return True


class SyncNormCallback(BaseCallback):
    def __init__(self, train_env, eval_env, sync_freq=1000):
        super().__init__()
        self.train_env = train_env
        self.eval_env  = eval_env
        self.sync_freq = int(sync_freq)

    def _on_step(self):
        if self.n_calls % self.sync_freq == 0:
            self.eval_env.obs_rms = copy.deepcopy(self.train_env.obs_rms)
        return True


class CurriculumCallback(BaseCallback):
    def __init__(self, inner_envs, advance_threshold=0.70,
                 advance_step=0.20, check_freq=5000, verbose=1):
        super().__init__(verbose)
        self.inner_envs        = inner_envs
        self.advance_threshold = advance_threshold
        self.advance_step      = advance_step
        self.check_freq        = check_freq
        self._recent_successes = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self._recent_successes.append(float(info.get("is_success", 0.0)))
                if len(self._recent_successes) > 100:
                    self._recent_successes.pop(0)

        if self.n_calls % self.check_freq != 0:
            return True
        if not self._recent_successes:
            return True

        sr      = float(np.mean(self._recent_successes))
        current = self.inner_envs[0].get_pool_reset_prob()
        if self.verbose:
            print(f"[curriculum] rollout_sr={sr:.3f}  pool_reset_prob={current:.2f}")
        if sr >= self.advance_threshold and current > 0.0:
            new_p = max(0.0, current - self.advance_step)
            for env in self.inner_envs:
                env.set_pool_reset_prob(new_p)
            if self.verbose:
                print(f"[curriculum] pool_reset_prob → {new_p:.2f}")
        return True


class StopTrainingOnSuccessRate(BaseCallback):
    def __init__(
        self,
        eval_env,
        save_dir,
        skill_name,
        eval_freq:       int   = 5000,
        n_eval_episodes: int   = 30,
        target_success:  float = 0.8,
        n_consecutive:   int   = 3,
        deterministic:   bool  = True,
        verbose:         int   = 1,
    ):
        super().__init__(verbose)
        self.eval_env        = eval_env
        self.save_dir        = save_dir
        self.skill_name      = skill_name
        self.eval_freq       = int(eval_freq)
        self.n_eval_episodes = int(n_eval_episodes)
        self.target_success  = float(target_success)
        self.n_consecutive   = int(n_consecutive)
        self.deterministic   = bool(deterministic)
        self._consec         = 0
        self.best            = -np.inf

    def _on_step(self) -> bool:
        if self.num_timesteps % self.eval_freq != 0:
            return True
        sr = float(evaluate_skill_success(
            self.model, self.eval_env,
            n_eval_episodes=self.n_eval_episodes,
            deterministic=self.deterministic,
        ))
        self.best = max(self.best, sr)
        if sr >= self.target_success:
            self._consec += 1
        else:
            self._consec = 0
        self.logger.record("eval/success_rate",        sr)
        self.logger.record("eval/success_best",        self.best)
        self.logger.record("eval/success_consecutive", self._consec)
        print(f"[EARLY STOP EVAL] step={self.num_timesteps} "
              f"eval_success={sr:.3f} (consec={self._consec}/{self.n_consecutive})")

        if sr == self.best:
            path = os.path.join(self.save_dir, f"best_{self.skill_name}")
            self.model.save(path + ".zip")
            self.training_env.save(path + "_vn.pkl")
            self.model.save_replay_buffer(path + "_replay_buffer.pkl")
            if self.verbose:
                print(f"[best] {self.skill_name} sr={sr:.3f} → saved")

        if self._consec >= self.n_consecutive:
            print(f"✅ Early stopping: success {sr:.3f} >= {self.target_success} "
                  f"for {self.n_consecutive} consecutive evals.")
            return False
        return True


class GradClipCallback(BaseCallback):
    def __init__(self, max_norm=0.5):
        super().__init__()
        self.max_norm = max_norm

    def _on_step(self) -> bool:
        for param in self.model.policy.parameters():
            if param.grad is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.policy.parameters(), self.max_norm
                )
        return True


class ReplayBufferCheckpointCallback(BaseCallback):
    def __init__(self, save_freq: int, save_path: str, name_prefix: str = "model", verbose: int = 1):
        super().__init__(verbose)
        self.save_freq = int(save_freq)
        self.save_path = save_path
        self.name_prefix = name_prefix

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            os.makedirs(self.save_path, exist_ok=True)
            rb_path = os.path.join(
                self.save_path,
                f"{self.name_prefix}_replay_buffer_{self.num_timesteps}_steps.pkl"
            )
            self.model.save_replay_buffer(rb_path)
            if self.verbose:
                print(f"[checkpoint] Saved replay buffer to {rb_path}")
        return True


class LiftHeightCurriculumCallback(BaseCallback):
    """
    Curriculum over lift_height with two fixes:
      - Reads rollout successes from info["episode"]["r"] or info["is_success"]
        (works with Monitor wrapper)
      - Optionally flushes replay buffer on stage advance to remove stale
        transitions from the previous height target
    """

    def __init__(
        self,
        inner_envs,
        eval_env,
        height_schedule,       # [(threshold, height), ...]
        check_freq=5000,
        flush_buffer_on_advance=True,
        verbose=1,
    ):
        super().__init__(verbose)
        self.inner_envs             = inner_envs
        self.eval_env               = eval_env
        self.height_schedule        = height_schedule
        self.check_freq             = check_freq
        self.flush_buffer_on_advance = flush_buffer_on_advance
        self._stage                 = 0
        self._recent_successes      = []

    def _on_step(self) -> bool:
        # ── collect per-episode success ──────────────────────────
        for info in self.locals.get("infos", []):
            # Monitor wrapper puts results under info["episode"]
            if "episode" in info:
                self._recent_successes.append(
                    float(info.get("is_success", 0.0))
                )
                if len(self._recent_successes) > 100:
                    self._recent_successes.pop(0)

        if self.n_calls % self.check_freq != 0:
            return True
        if not self._recent_successes:
            return True
        if self._stage >= len(self.height_schedule):
            return True

        sr = float(np.mean(self._recent_successes))
        threshold, next_height = self.height_schedule[self._stage]
        current_height = self.inner_envs[0].lift_height

        if self.verbose:
            print(f"[lift curriculum] sr={sr:.3f}  lift_height={current_height:.3f}"
                  f"  stage={self._stage}/{len(self.height_schedule)}")

        self.logger.record("curriculum/sr", sr)
        self.logger.record("curriculum/stage", self._stage)
        self.logger.record("curriculum/lift_height", current_height)

        if sr >= threshold:
            # advance all train envs
            for env in self.inner_envs:
                env.lift_height = next_height
                env._lift_goal  = None   # force recompute on next reset

            # advance eval env — handle Monitor wrapping
            # try:
            #     eval_inner = self.eval_env.venv.envs[0]
            #     # if wrapped in Monitor, unwrap to get the actual env
            #     if hasattr(eval_inner, 'env'):
            #         eval_inner = eval_inner.env
            #     eval_inner.lift_height = next_height
            #     eval_inner._lift_goal  = None
            # except Exception as e:
            #     print(f"[lift curriculum] WARNING: couldn't update eval env: {e}")
            try:
                eval_inner = _unwrap_to_skill_env(self.eval_env.venv.envs[0])
                eval_inner.lift_height = next_height
                eval_inner._lift_goal  = None
            except Exception as e:
                print(f"[lift curriculum] WARNING: couldn't update eval env: {e}")
            self._stage += 1
            self._recent_successes.clear()   # reset SR tracking for new stage

            # ── FIX 5: flush stale replay buffer ─────────────────
            if self.flush_buffer_on_advance and hasattr(self.model, 'replay_buffer'):
                old_size = self.model.replay_buffer.size()
                self.model.replay_buffer.reset()
                if self.verbose:
                    print(f"[lift curriculum] flushed replay buffer "
                          f"({old_size} transitions removed)")

            if self.verbose:
                print(f"[lift curriculum] ✅ stage {self._stage}: "
                      f"lift_height → {next_height:.3f}")

        return True
