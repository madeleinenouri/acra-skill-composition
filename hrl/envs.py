"""Panda Lift environment and skill-specific action, reward and reset logic."""

from collections import OrderedDict

import gymnasium as gym
import numpy as np
import robosuite as suite
from gymnasium import spaces
from robosuite.wrappers import GymWrapper


def _as_flat_obs(x) -> np.ndarray:
    if isinstance(x, tuple):
        x = x[0]
    if isinstance(x, (dict, OrderedDict)):
        keys = sorted(list(x.keys()))
        parts = [np.asarray(x[k], dtype=np.float32).ravel() for k in keys]
        return np.concatenate(parts, axis=0).astype(np.float32)
    return np.asarray(x, dtype=np.float32).ravel()


def _robosuite_obs_dict(rs_env):
    if hasattr(rs_env, "_get_observations"):
        return rs_env._get_observations()
    if hasattr(rs_env, "_get_obs"):
        return rs_env._get_obs()
    if hasattr(rs_env, "_get_observation"):
        return rs_env._get_observation()
    raise AttributeError("robosuite env has no observation getter")


def gw_vector_obs_from_current_state(gw: GymWrapper, rs_env) -> np.ndarray:
    obs_dict = _robosuite_obs_dict(rs_env)
    if hasattr(gw, "_filter_obs"):
        obs_dict = gw._filter_obs(obs_dict)
    if hasattr(gw, "_flatten_obs"):
        vec = gw._flatten_obs(obs_dict)
    elif hasattr(gw, "flatten_obs"):
        vec = gw.flatten_obs(obs_dict)
    else:
        vec = _as_flat_obs(obs_dict)
    return _as_flat_obs(vec)


class RobosuiteSkillEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        reset_pool: np.ndarray | None,
        skill: str,
        horizon: int = 200,
        dist_thr: float = 0.04,
        camera_name: str = "frontview",
        width: int = 512,
        height: int = 512,
        cube_body_name: str = "cube_main",
        grip_site_name: str = "gripper0_right_grip_site",
        pool_reset_prob: float = 1.0,
        train_mode: bool = True,
        reset_mode: str = "pool",
        terminate_on_success: bool = True,
        debug_print: bool = False,

        # action filtering
        pos_scale: float = 0.25,
        rot_scale: float = 0.04,
        pos_deadzone: float = 0.02,
        rot_deadzone: float = 0.10,
        ema: float = 0.85,
        max_delta: float = 0.12,
        freeze_rot_steps: int = 20,
        # keep False for grasp — rotation needed for pose exploration
        disable_rotation_for_skills: bool = False,

        # smoothness penalties
        use_smoothness_penalty: bool = True,
        w_rot: float = 0.01,
        w_jerk: float = 0.02,

        # ── GRASP CONFIG (v2 — recoverable trigger) ──────────────
        grasp_align_dist: float = 0.025,
        grasp_align_finger_dot: float = 0.70,
        grasp_retry_steps: int = 20,
        grasp_max_retries: int = 5,
        grasp_close_arm_damp: float = 0.30,
    ):
        super().__init__()

        self.reset_mode = str(reset_mode)
        self.reset_pool = np.asarray(reset_pool) if reset_pool is not None else None
        self.skill = str(skill)
        self.horizon = int(horizon)
        self.dist_thr = float(dist_thr)
        self.debug_print = bool(debug_print)

        self.camera_name = camera_name
        self.width = int(width)
        self.height = int(height)

        self.lift_height = 0.03
        self.lift_goal_mode = "relative_z"
        self.lift_abs_z = None
        self._lift_goal = None

        # stricter lift reset acceptance
        self.lift_reset_xy_max = 0.020
        self.lift_reset_z_max = 0.030
        self.lift_reset_close_prog_min = 1.0

        # per-step shaping (lift)
        self._prev_cube_z = None
        self._prev_grip_z = None
        self.cube_body_name = cube_body_name
        self.grip_site_name = grip_site_name

        self.lift_settle_steps = 10
        self.lift_settle_grip_sign = +1.0
        self.terminate_on_success = bool(terminate_on_success)

        self.force_lift_script = False
        self.lift_axis_dim = 2
        self.lift_axis_sign = +1.0
        self.lift_axis_mag = 0.4

        self.pool_reset_prob = float(pool_reset_prob)
        self._cube_z0 = 0.0
        self.t = 0

        # action filtering config
        self.pos_scale = float(pos_scale)
        self.rot_scale = float(rot_scale)
        self.pos_deadzone = float(pos_deadzone)
        self.rot_deadzone = float(rot_deadzone)
        self.ema = float(ema)
        self.max_delta = float(max_delta)
        self.freeze_rot_steps = int(freeze_rot_steps)
        self.disable_rotation_for_skills = bool(disable_rotation_for_skills)

        self.use_smoothness_penalty = bool(use_smoothness_penalty)
        self.w_rot = float(w_rot)
        self.w_jerk = float(w_jerk)

        # ── grasp config v2 ──────────────────────────────────────
        self.grasp_align_dist = float(grasp_align_dist)
        self.grasp_align_finger_dot = float(grasp_align_finger_dot)
        self.grasp_retry_steps = int(grasp_retry_steps)
        self.grasp_max_retries = int(grasp_max_retries)
        self.grasp_close_arm_damp = float(grasp_close_arm_damp)

        # grasp runtime state
        self._grasp_aligned = False
        self._grasp_hold_count  = 0
        self._close_settle_count = 0
        self._contact_bonus_given = False
        self._grasp_pose_best = 0.0
        self._grasp_retry_count = 0
        self._grasp_aligned_step = 0
        self.close_settle_steps = 3

        # create robosuite env
        self._rs = suite.make(
            env_name="Lift",
            robots="Panda",
            has_renderer=False,
            has_offscreen_renderer=bool(not train_mode),
            render_camera=camera_name if (not train_mode) else None,
            ignore_done=True,
            use_camera_obs=False,
            reward_shaping=False,
            control_freq=20,
        )

        self._gw = GymWrapper(self._rs)

        _ = self._gw.reset()
        obs0 = gw_vector_obs_from_current_state(self._gw, self._rs)
        obs_dim = int(obs0.shape[0])

        self.observation_space = spaces.Box(
            low=np.full((obs_dim,), -np.inf, dtype=np.float32),
            high=np.full((obs_dim,), np.inf, dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = self._gw.action_space

        self._cube_body_id, self._cube_body_name_used = self._find_cube_body_id()
        self._grip_site_id, self._grip_site_name_used = self._find_grip_site_id()

        self._finger_j1 = self._must_joint_id("gripper0_right_finger_joint1")
        self._finger_j2 = self._must_joint_id("gripper0_right_finger_joint2")

        self._cube_geom_set = {self._must_geom_id("cube_g0")}
        self._pad1 = self._must_geom_id("gripper0_right_finger1_pad_collision")
        self._pad2 = self._must_geom_id("gripper0_right_finger2_pad_collision")
        self._pad_geom_set = {self._pad1, self._pad2}

        self._a_prev = np.zeros(self.action_space.shape[0], dtype=np.float32)
        self._a_prev_cost = None

    # ---------- helpers ----------

    @property
    def sim(self):
        return self._rs.sim

    def set_state_from_flat(self, flat_state: np.ndarray):
        self.sim.set_state_from_flattened(np.asarray(flat_state).ravel())
        self.sim.forward()

    def _get_obs(self) -> np.ndarray:
        return gw_vector_obs_from_current_state(self._gw, self._rs)

    def get_raw_obs(self) -> np.ndarray:
        return self._get_obs()

    def _find_cube_body_id(self):
        names = list(self._rs.sim.model.body_names)
        if self.cube_body_name in names:
            return self._rs.sim.model.body_name2id(self.cube_body_name), self.cube_body_name
        for nm in names:
            if "cube" in nm:
                return self._rs.sim.model.body_name2id(nm), nm
        raise RuntimeError(f"Could not find cube body. Available bodies: {names[:30]}")

    def _find_grip_site_id(self):
        names = list(self._rs.sim.model.site_names)
        if self.grip_site_name in names:
            return self._rs.sim.model.site_name2id(self.grip_site_name), self.grip_site_name
        for nm in ["robot0_right_grip_site", "gripper0_right_grip_site", "robot0_grip_site", "grip_site"]:
            if nm in names:
                return self._rs.sim.model.site_name2id(nm), nm
        for nm in names:
            if "grip" in nm:
                return self._rs.sim.model.site_name2id(nm), nm
        raise RuntimeError(f"Could not find grip site. Available sites: {names[:30]}")

    def _must_joint_id(self, name: str) -> int:
        sim = self._rs.sim
        if name not in sim.model.joint_names:
            raise RuntimeError(f"Missing joint: {name}")
        return sim.model.joint_name2id(name)

    def _must_geom_id(self, name: str) -> int:
        sim = self._rs.sim
        if name not in sim.model.geom_names:
            raise RuntimeError(f"Missing geom: {name}")
        return sim.model.geom_name2id(name)

    def _contact_between_sets(self, set_a: set, set_b: set) -> bool:
        sim = self._rs.sim
        n = int(sim.data.ncon)
        for c in sim.data.contact[:n]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in set_a and g2 in set_b) or (g2 in set_a and g1 in set_b):
                return True
        return False

    def _cube_pad_contact(self) -> bool:
        return self._contact_between_sets(self._cube_geom_set, self._pad_geom_set)

    def _cube_pad_contact_detail(self):
        sim = self._rs.sim
        n = int(sim.data.ncon)
        pad1 = False
        pad2 = False
        any_contact = False
        for c in sim.data.contact[:n]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self._cube_geom_set and g2 == self._pad1) or \
               (g2 in self._cube_geom_set and g1 == self._pad1):
                pad1 = True
                any_contact = True
            if (g1 in self._cube_geom_set and g2 == self._pad2) or \
               (g2 in self._cube_geom_set and g1 == self._pad2):
                pad2 = True
                any_contact = True
        return bool(any_contact), bool(pad1), bool(pad2)

    def _dist_eef_cube(self) -> float:
        sim = self._rs.sim
        grip_pos = np.asarray(sim.data.site_xpos[self._grip_site_id], dtype=np.float32)
        cube_pos = np.asarray(sim.data.body_xpos[self._cube_body_id], dtype=np.float32)
        return float(np.linalg.norm(grip_pos - cube_pos))

    def _relative_grip_cube(self):
        sim = self._rs.sim
        grip_pos = np.asarray(sim.data.site_xpos[self._grip_site_id], dtype=np.float32)
        cube_pos = np.asarray(sim.data.body_xpos[self._cube_body_id], dtype=np.float32)
        rel = grip_pos - cube_pos
        return grip_pos, cube_pos, rel

    def _cube_z(self) -> float:
        return float(self._rs.sim.data.body_xpos[self._cube_body_id][2])

    def _true_dist(self) -> float:
        sim = self._rs.sim
        grip_pos = np.asarray(sim.data.site_xpos[self._grip_site_id], dtype=np.float32)
        cube_pos = np.asarray(sim.data.body_xpos[self._cube_body_id], dtype=np.float32)
        return float(np.linalg.norm(grip_pos - cube_pos))

    def _is_near_object(self) -> bool:
        return self._dist_eef_cube() < min(0.035, self.dist_thr)

    def _is_grasped(self) -> bool:
        return bool(self._cube_pad_contact() and self._is_near_object())

    def set_pool_reset_prob(self, p: float):
        self.pool_reset_prob = float(np.clip(p, 0.0, 1.0))

    def get_pool_reset_prob(self):
        return float(self.pool_reset_prob)

    def _gripper_metrics(self, contact: bool | None = None):
        raw  = _robosuite_obs_dict(self._rs)
        q    = np.asarray(raw["robot0_gripper_qpos"], dtype=np.float32)
        qmag = float(np.mean(np.abs(q)))

        q_open = 0.04    # true Panda fully-open gripper qpos magnitude
        q_min  = 0.001
        denom  = max(1e-6, q_open - q_min)
        close_prog = float(np.clip((q_open - qmag) / denom, 0.0, 1.0))

        if contact is None:
            contact = self._cube_pad_contact()

        if contact:
            closed = close_prog >= 0.35
        else:
            closed = close_prog >= 0.75   # fingers nearly touching, no object

        return closed, close_prog, float(q[0]), float(q[1])


    def _sync_controller_goal(self):
        """
        After loading a sim state via set_state_from_flattened,
        sync the OSC controller's internal goal/reference to match
        the current EEF pose. Without this, 'zero delta' actions
        cause the arm to fly back to the old controller goal.

        Path: robot.part_controllers["right"] → OperationalSpaceController
        """
        sim = self._rs.sim
        grip_pos = sim.data.site_xpos[self._grip_site_id].copy()
        grip_mat = sim.data.site_xmat[self._grip_site_id].reshape(3, 3).copy()

        osc = self._rs.robots[0].part_controllers["right"]

        # Goal — where the controller is trying to move TO
        osc.goal_pos = grip_pos.copy()
        osc.goal_ori = grip_mat.copy()

        # Origin — the reference frame origin for delta commands
        osc.origin_pos = grip_pos.copy()
        osc.origin_ori = grip_mat.copy()

        # Ref — current tracked EEF state
        osc.ref_pos = grip_pos.copy()
        osc.ref_ori_mat = grip_mat.copy()

        # Initial ref — used by some interpolation modes
        if hasattr(osc, "initial_ref_pos"):
            osc.initial_ref_pos = grip_pos.copy()
        if hasattr(osc, "initial_ref_ori_mat"):
            osc.initial_ref_ori_mat = grip_mat.copy()

        # Reset interpolators so they don't drag toward old goals
        if hasattr(osc, "interpolator_pos") and osc.interpolator_pos is not None:
            if hasattr(osc.interpolator_pos, "set_goal"):
                osc.interpolator_pos.set_goal(grip_pos.copy())
        if hasattr(osc, "interpolator_ori") and osc.interpolator_ori is not None:
            if hasattr(osc.interpolator_ori, "set_goal"):
                osc.interpolator_ori.set_goal(grip_mat.copy())
    # ---------- action filtering ----------

    def _filter_action(self, action: np.ndarray) -> np.ndarray:
        a = np.asarray(action, dtype=np.float32).copy()
        a = np.clip(a, -1.0, 1.0)

        # ── reach: xyz only, no rotation, gripper locked open ────────
        if self.skill == "reach":
            a[:3] = np.clip(a[:3], -0.3, 0.3)
            if a.shape[0] >= 6:
                a[3:6] = 0.0
            if a.shape[0] >= 7:
                a[6] = -1.0
            self._a_prev = a.copy()
            return a

        grip = a[6].copy() if a.shape[0] >= 7 else None

        # ── skill-specific deadzones ─────────────────────────────────
        if self.skill == "grasp":
            pdz = 0.01
            rdz = 0.08
        else:
            pdz = self.pos_deadzone
            rdz = self.rot_deadzone

        a[0:3] *= (np.abs(a[0:3]) >= pdz).astype(np.float32)
        a[3:6] *= (np.abs(a[3:6]) >= rdz).astype(np.float32)

        a[0:3] *= self.pos_scale
        a[3:6] *= self.rot_scale

        if self.disable_rotation_for_skills and self.skill in ["reach", "lift"]:
            a[3:6] = 0.0
        if self.t < int(self.freeze_rot_steps) and self.skill != "grasp":
            a[3:6] = 0.0

        a_arm    = a[:6]
        prev_arm = self._a_prev[:6]

        # ── FIX 3: skill-specific EMA and max_delta ──────────────────
        if self.skill == "grasp":
            cur_ema       = 0.65
            cur_max_delta = 0.15
        elif self.skill == "lift":
            cur_ema       = 0.30
            cur_max_delta = 0.15
        else:
            cur_ema       = self.ema
            cur_max_delta = self.max_delta

        da    = np.clip(a_arm - prev_arm, -cur_max_delta, cur_max_delta)
        a_arm = prev_arm + da
        a_arm = cur_ema * prev_arm + (1.0 - cur_ema) * a_arm
        a[:6] = a_arm

        # ── gripper control ──────────────────────────────────────────
        if grip is not None:
            if self.skill == "grasp" and self._grasp_aligned:
                a[6]   = 1.0
                a[3:6] = 0.0
                closed, close_prog, _, _ = self._gripper_metrics()
                if not closed:
                    a[0:3] *= self.grasp_close_arm_damp
                else:
                    a[2] = max(float(a[2]), 0.15)
                    a[0] = 0.0
                    a[1] = 0.0
            elif self.skill == "grasp":
                a[6] = -1.0

            # ── FIX 4: force gripper closed during lift ──────────────
            elif self.skill == "lift":
                a[6] = 1.0            # always close — don't let the policy open it

            else:
                a[6] = np.clip(grip, -1.0, 1.0)

        self._a_prev = a.copy()
        return a

    # ---------- reward ----------

    def _skill_reward_success(self):
        dist    = self._dist_eef_cube()
        contact = self._cube_pad_contact()
        closed, close_prog, q1, q2 = self._gripper_metrics(contact=contact)

        # ------------------------------------------------------------------
        # Reach
        # ------------------------------------------------------------------
        if self.skill == "reach":
            success = dist < self.dist_thr
            reward  = -dist + (1.0 if success else 0.0)
            aux     = {"dist": dist, "success": success}
            return float(reward), bool(success), aux


 # ------------------------------------------------------------------
        # Grasp — clean reward
        #
        # The policy controls position + orientation. That's it.
        # The script handles close/lift after trigger.
        #
        # Reward = pose_quality + success_bonus
        #   pose_quality: how close to a good grasp pose (0 to 1)
        #   success_bonus: +5 when grasp confirmed
        #
        # pose_quality = proximity * orientation
        #   proximity:   1 at cube, 0 at 8cm+
        #   orientation: average of approach_dot and finger_dot (0 to 1)
        # ------------------------------------------------------------------
        elif self.skill == "grasp":
            sim = self._rs.sim
            grip_pos, cube_pos, rel = self._relative_grip_cube()
            dist = float(np.linalg.norm(rel))

            # ── orientation from rotation matrices ───────────────
            grip_mat = sim.data.site_xmat[self._grip_site_id].reshape(3, 3)
            cube_mat = sim.data.body_xmat[self._cube_body_id].reshape(3, 3)
            # approach: gripper z-axis pointing toward cube
            grip_z      = grip_mat[:, 2]
            toward_cube = -rel / max(dist, 1e-6)
            approach_dot = float(np.clip(np.dot(grip_z, toward_cube), 0.0, 1.0))
            # fingers: gripper x-axis parallel to cube x or y
            finger_vec = grip_mat[:, 0]
            finger_dot = float(max(
                abs(np.dot(finger_vec, cube_mat[:, 0])),
                abs(np.dot(finger_vec, cube_mat[:, 1])),
            ))
            # ── reward signal ────────────────────────────────
            proximity    = float(np.clip(1.0 - dist / 0.08, 0.0, 1.0))
            orientation  = 0.3 * approach_dot + 0.7 * finger_dot
            pose_quality = proximity * orientation   # 0 to 1

            # (1) per-step time penalty — dwelling is always costly
            reward = -0.02

            # (2) dense pose reward, IMPROVEMENT-only and gated OFF after alignment.
            #     telescopes to <=1 total per episode, so it can't be farmed by
            #     hovering — standing still earns nothing.
            if not self._contact_bonus_given:
                if pose_quality > self._grasp_pose_best:
                    reward += (pose_quality - self._grasp_pose_best)
                    self._grasp_pose_best = pose_quality

            # one-time alignment bonus when first entering trigger zone
            if (dist < self.grasp_align_dist and approach_dot > 0.5
                    and not self._contact_bonus_given):
                reward += 1.0
                self._contact_bonus_given = True

            # proximity   = float(np.clip(1.0 - dist / 0.08, 0.0, 1.0))
            # orientation = 0.3 * approach_dot + 0.7 * finger_dot
            # reward      = proximity * orientation   # 0 to 1
            # if dist < 0.05:
            #     reward += 0.5 * (1.0 - dist / 0.05)
            #     reward += 0.3 * approach_dot
            # if dist < 0.035:
            #     reward += 0.5 * (1.0 - dist / 0.035)
            # if dist < 0.025 and approach_dot > 0.5:
            #     reward += 1.0
            # ── trigger to close ──────────────────────────────────────────
            if (dist < self.grasp_align_dist
                    and approach_dot > 0.5
                    and finger_dot   > 0.7):
                self._grasp_aligned = True

            if self._grasp_aligned:
                self._close_settle_count += 1
            else:
                self._close_settle_count = 0

            # ── success ──────────────────────────────────────────
            any_contact, pad1, pad2 = self._cube_pad_contact_detail()
            both_pads = bool(pad1 and pad2)
            cube_z    = self._cube_z()
            can_validate_lift = self._close_settle_count >= self.close_settle_steps
            tiny_lift = bool(can_validate_lift and (cube_z > (self._cube_z0 + 0.005)))
            success_now = self._grasp_aligned and both_pads and tiny_lift
            if success_now:
                self._grasp_hold_count += 1
            else:
                self._grasp_hold_count = 0
            success = self._grasp_hold_count >= 2
            if success:
                reward += 10.0

            aux = {
                "dist": dist,
                "approach_dot": approach_dot,
                "finger_dot": finger_dot,
                "proximity": proximity,
                "orientation": orientation,
                "aligned": bool(self._grasp_aligned),
                "any_contact": bool(any_contact),
                "both_pads": bool(both_pads),
                "tiny_lift": bool(tiny_lift),
                "close_settle_count": int(self._close_settle_count),
                "grasp_hold_count": int(self._grasp_hold_count),
                "success": bool(success),
            }
            return float(reward), bool(success), aux

        # ------------------------------------------------------------------
        # Lift
        # ------------------------------------------------------------------
        elif self.skill == "lift":
            grip_pos = np.asarray(
                self._rs.sim.data.site_xpos[self._grip_site_id], dtype=np.float32
            )
            cube_pos = np.asarray(
                self._rs.sim.data.body_xpos[self._cube_body_id], dtype=np.float32
            )

            cube_z = float(cube_pos[2])
            grip_z = float(grip_pos[2])
            z0     = float(self._cube_z0)

            if self._lift_goal is None:
                z_goal = z0 + float(self.lift_height)
            else:
                z_goal = float(self._lift_goal[2])

            dz      = cube_z - z0
            dz_goal = max(1e-6, (z_goal - z0))
            prog    = float(np.clip(dz / dz_goal, 0.0, 1.0))

            target_err = float(abs(cube_z - z_goal))
            success    = bool(cube_z >= z_goal)

            cube_dz_step = 0.0 if self._prev_cube_z is None else float(cube_z - self._prev_cube_z)
            grip_dz_step = 0.0 if self._prev_grip_z is None else float(grip_z - self._prev_grip_z)

            any_contact, pad1, pad2 = self._cube_pad_contact_detail()
            both_pads = bool(pad1 and pad2)

            reward = 0.0

            new_high = max(0.0, cube_z - self._cube_z_max)
            if any_contact and new_high > 0:
                reward += 500.0 * new_high
            self._cube_z_max = max(self._cube_z_max, cube_z)

            if success:
                reward += 5.0
            aux = {
                "dist":         dist,
                "prog":         prog,
                "cube_z":       cube_z,
                "z_goal":       z_goal,
                "target_err":   target_err,
                "cube_dz_step": cube_dz_step,
                "grip_dz_step": grip_dz_step,
                "both_pads":    both_pads,
                "any_contact":  any_contact,
                "close_prog":   close_prog,
                "success":      success,
            }
            return float(reward), bool(success), aux

        # ------------------------------------------------------------------
        # Fallback
        # ------------------------------------------------------------------
        success = dist < self.dist_thr
        reward  = -dist + (1.0 if success else 0.0)
        aux     = {"dist": dist, "success": success}
        return float(reward), bool(success), aux

    # ---------- reset ----------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0

        # reset grasp state
        self._close_settle_count = 0
        self._grasp_hold_count = 0
        self._grasp_aligned = False
        self._contact_bonus_given = False
        self._grasp_pose_best = 0.0
        self._grasp_retry_count = 0
        self._grasp_aligned_step = 0
        self._a_prev      = np.zeros(self.action_space.shape[0], dtype=np.float32)
        self._a_prev_cost = None

        _ = self._gw.reset()

        if self.reset_mode == "random":
            use_pool = False
        else:
            use_pool = (
                self.reset_pool is not None
                and len(self.reset_pool) > 0
                and (self.np_random.random() < self.pool_reset_prob)
            )

        if use_pool:
            max_tries = 60
            ok = False

            for _ in range(max_tries):
                idx = int(self.np_random.integers(len(self.reset_pool)))
                s   = self.reset_pool[idx]
                self._rs.sim.set_state_from_flattened(np.asarray(s).ravel())
                self._rs.sim.forward()
                self._sync_controller_goal()

                if self.skill == "grasp":
                    raw   = _robosuite_obs_dict(self._rs)
                    q     = np.asarray(raw["robot0_gripper_qpos"], dtype=np.float32)
                    qmag  = float(np.mean(np.abs(q)))
                    q_ref = 0.04
                    close_prog_raw = float(np.clip(
                        (q_ref - qmag) / max(1e-6, q_ref - 0.001), 0.0, 1.0
                    ))
                    dist_now    = self._dist_eef_cube()
                    any_contact = self._cube_pad_contact()
                    _, _, rel   = self._relative_grip_cube()
                    xy_dist     = float(np.linalg.norm(rel[:2]))
                    z_dist      = float(abs(rel[2]))

                    ok = (
                        (0.01 < dist_now < 0.10)
                        and (xy_dist        < 0.06)
                        and (z_dist         < 0.07)
                        and (not any_contact)
                        and (close_prog_raw < 0.25)
                        and (abs(q[0])      > 0.03)
                        and (abs(q[1])      > 0.03)
                    )

                elif self.skill == "lift":
                    # any_contact, pad1, pad2 = self._cube_pad_contact_detail()
                    # both_pads = bool(pad1 and pad2)
                    # raw   = _robosuite_obs_dict(self._rs)
                    # q     = np.asarray(raw["robot0_gripper_qpos"], dtype=np.float32)
                    # qmag  = float(np.mean(np.abs(q)))
                    # _, _, rel = self._relative_grip_cube()
                    # xy_dist   = float(np.linalg.norm(rel[:2]))
                    # z_dist    = float(abs(rel[2]))
                    # ok = (
                    #     both_pads
                    #     and (xy_dist < 0.02)
                    #     and (z_dist  < 0.03)
                    #     and (0.015 < qmag < 0.035)
                    # )
                    any_contact, pad1, pad2 = self._cube_pad_contact_detail()
                    _, _, rel = self._relative_grip_cube()
                    xy_dist   = float(np.linalg.norm(rel[:2]))
                    z_dist    = float(abs(rel[2]))
                    cube_z    = self._cube_z()
                    ok = (
                        any_contact
                        and (xy_dist < 0.02)
                        and (z_dist  < 0.03)
                        and (cube_z  > 0.822)
                    )

                else:
                    ok = True

                if ok:
                    break

            if (not ok) and self.debug_print:
                print(f"[reset] no valid pool state found for skill={self.skill}; using default reset")

        # force open gripper for reach/grasp
        if self.skill in ["reach", "grasp"]:
            self._sync_controller_goal()
            a_open = np.zeros(self.action_space.shape[0], dtype=np.float32)
            if a_open.shape[0] >= 7:
                a_open[6] = -1.0
            for _ in range(5):
                self._gw.step(self._filter_action(a_open))
            self._rs.sim.forward()

        # settle grasp for lift
        if self.skill == "lift":
            self._sync_controller_goal()
            settle_steps = int(getattr(self, "lift_settle_steps", 10))
            grip_sign    = float(getattr(self, "lift_settle_grip_sign", +1.0))
            a_hold = np.zeros(self.action_space.shape[0], dtype=np.float32)
            if a_hold.shape[0] >= 7:
                a_hold[6] = grip_sign
            for _ in range(settle_steps):
                self._gw.step(self._filter_action(a_hold))
            self._rs.sim.forward()

        # measure open baseline AFTER final reset state is settled
        raw = _robosuite_obs_dict(self._rs)
        self._q_open_mag    = float(np.mean(np.abs(raw["robot0_gripper_qpos"])))
        self._q_open_ep_max = float(self._q_open_mag)

        obs = self._get_obs()
        assert obs.shape == self.observation_space.shape, (
            f"reset obs shape {obs.shape} != declared {self.observation_space.shape}"
        )

        self._cube_z0 = self._cube_z()
        self._cube_z_max = self._cube_z0
        cube_pos0 = np.asarray(self._rs.sim.data.body_xpos[self._cube_body_id], dtype=np.float32).copy()
        grip_pos0 = np.asarray(self._rs.sim.data.site_xpos[self._grip_site_id], dtype=np.float32).copy()

        goal    = cube_pos0.copy()
        goal[2] = float(self._cube_z0 + self.lift_height)
        self._lift_goal = goal

        self._prev_cube_z = float(cube_pos0[2])
        self._prev_grip_z = float(grip_pos0[2])

        if self.debug_print:
            obs_dict = _robosuite_obs_dict(self._rs)
            print(f"[reset] skill={self.skill}")
            print(f"[reset] eef_pos={obs_dict.get('robot0_eef_pos', 'N/A')}")
            print(f"[reset] gripper_qpos={obs_dict.get('robot0_gripper_qpos', 'N/A')}")

        info = {
            "dist":            self._true_dist(),
            "cube_z0":         float(self._cube_z0),
            "used_pool_reset": bool(use_pool),
        }
        return obs, info
    # ---------- step ----------

    def step(self, action):
        self.t += 1

        if self.debug_print:
            print(f"[step t={self.t}] raw action: {action}")

        action = self._filter_action(action)

        if self.debug_print:
            print(f"[step t={self.t}] filtered action: {action}")

        _ = self._gw.step(action)

        obs = self._get_obs()
        assert obs.shape == self.observation_space.shape, (
            f"step obs shape {obs.shape} != declared {self.observation_space.shape}"
        )

        reward, success, aux = self._skill_reward_success()

        # update per-step lift trackers
        if self.skill == "lift":
            self._prev_cube_z = float(self._rs.sim.data.body_xpos[self._cube_body_id][2])
            self._prev_grip_z = float(self._rs.sim.data.site_xpos[self._grip_site_id][2])

        # smoothness penalties on filtered action
        if self.use_smoothness_penalty and self.skill != "lift" and (action.shape[0] >= 6):
            rot_mag = float(np.linalg.norm(action[3:6]))
            if self._a_prev_cost is None:
                self._a_prev_cost = action.copy()
            jerk = float(np.linalg.norm(action - self._a_prev_cost))
            self._a_prev_cost = action.copy()
            reward -= self.w_rot * rot_mag
            reward -= self.w_jerk * jerk
            aux.update({"rot_mag": rot_mag, "jerk": jerk})

        terminated = bool(self.terminate_on_success and success)
        truncated = (self.t >= self.horizon)

        info = dict(aux)
        info["is_success"] = bool(success)

        if self.debug_print:
            print(f"[step t={self.t}] reward={reward:.4f} success={success} "
                  f"aligned={self._grasp_aligned} terminated={terminated}")

        return obs, float(reward), terminated, truncated, info

    # ---------- render / close ----------

    def render(self):
        return self._rs.sim.render(
            height=self.height,
            width=self.width,
            camera_name=self.camera_name,
        )

    def close(self):
        try:
            self._rs.close()
        except Exception:
            pass
