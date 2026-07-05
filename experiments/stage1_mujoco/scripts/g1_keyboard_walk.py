#!/usr/bin/env python3
"""
G1 53DOF 键盘控制行走 (RL policy)
↑ 加速前进  ↓ 减速/后退  ← → 调整转向
R 停止  P 暂停  Backspace 重置  空格 下蹲  1-3 调速

依赖: mujoco, torch, numpy, pyyaml (无需 pynput)
"""

import os
import time
import collections
import yaml
import numpy as np
import torch
import mujoco
import mujoco.viewer

REPO_ROOT = "/mnt/e/wsl_all_projects/github_repos/project_github/robot-unitree-g1"
SCENE_PATH = os.path.join(REPO_ROOT, "resources", "g1", "scene_minimal.xml")


# ═══════════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════════

def quat_rotate_inverse(q, v):
    q_conj = np.array([q[0], -q[1], -q[2], -q[3]])
    w, x, y, z = q_conj[0], q_conj[1], q_conj[2], q_conj[3]
    return np.array([
        v[0]*(w*w+x*x-y*y-z*z) + v[1]*2*(x*y-w*z)   + v[2]*2*(x*z+w*y),
        v[0]*2*(x*y+w*z)   + v[1]*(w*w-x*x+y*y-z*z) + v[2]*2*(y*z-w*x),
        v[0]*2*(x*z-w*y)   + v[1]*2*(y*z+w*x)   + v[2]*(w*w-x*x-y*y+z*z),
    ])


def get_gravity_orientation(quat):
    return quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0]))


# ═══════════════════════════════════════════════════════════════
# SquatController（与训练 observation 完全一致）
# ═══════════════════════════════════════════════════════════════

class SquatController:
    def __init__(self, model, data, cfg):
        self.model = model; self.data = data
        self.joint_names = [
            "left_hip_pitch_joint","left_hip_roll_joint","left_hip_yaw_joint",
            "left_knee_joint","left_ankle_pitch_joint","left_ankle_roll_joint",
            "right_hip_pitch_joint","right_hip_roll_joint","right_hip_yaw_joint",
            "right_knee_joint","right_ankle_pitch_joint","right_ankle_roll_joint",
            "waist_yaw_joint",
            "left_shoulder_pitch_joint","left_shoulder_roll_joint","left_shoulder_yaw_joint",
            "left_elbow_joint","left_wrist_roll_joint","left_wrist_pitch_joint","left_wrist_yaw_joint",
            "right_shoulder_pitch_joint","right_shoulder_roll_joint","right_shoulder_yaw_joint",
            "right_elbow_joint","right_wrist_roll_joint","right_wrist_pitch_joint","right_wrist_yaw_joint",
        ]
        self.n_joints = len(self.joint_names)
        self.control_decimation = cfg["control_decimation"]
        self.obs_history_len   = cfg.get("obs_history_len", 6)
        self.num_actions       = cfg["num_actions"]
        self.kps = np.array(cfg["kps"][:12])
        self.kds = np.array(cfg["kds"][:12])
        self.default_angles_leg = np.array(cfg["default_angles"][:12])
        self.dof_pos_scale = cfg.get("dof_pos_scale", 1.0)
        self.dof_vel_scale = cfg.get("dof_vel_scale", 0.05)
        self.ang_vel_scale  = cfg.get("ang_vel_scale", 0.25)
        self.action_scale   = cfg.get("action_scale", 0.25)
        self.cmd_scale      = np.array(cfg.get("cmd_scale", [2.0, 2.0, 0.25]))
        self.cmd            = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.default_height = cfg.get("height_cmd", 0.80)
        self.height_cmd     = self.default_height
        self.is_squatting   = False

        policy_path = os.path.join(REPO_ROOT, "pre_train", "g1", "policy.pt")
        self.policy = torch.jit.load(policy_path); self.policy.eval()
        self.action = np.zeros(self.num_actions, dtype=np.float32)
        self.obs_history = collections.deque(maxlen=self.obs_history_len)
        single_obs, self.single_obs_dim = self._compute_observation()
        for _ in range(self.obs_history_len):
            self.obs_history.append(np.zeros_like(single_obs))
        print(f"[Squat] joints={self.n_joints} obs={self.single_obs_dim}x{self.obs_history_len}")

    def start(self):
        self.action[:] = 0.0; self.cmd[:] = 0.0

    def toggle_squat(self):
        self.is_squatting = not self.is_squatting
        if self.is_squatting:
            self.cmd[:] = 0.0
            self.height_cmd = self.default_height - 0.3
        else:
            self.height_cmd = self.default_height
        print(f"[下蹲] {'ON' if self.is_squatting else 'OFF'}")

    def set_cmd(self, fwd, lat, turn):
        self.cmd[0] = fwd; self.cmd[1] = lat; self.cmd[2] = turn

    def _compute_observation(self):
        qj = np.zeros(self.n_joints, dtype=np.float32)
        dqj = np.zeros(self.n_joints, dtype=np.float32)
        for i, name in enumerate(self.joint_names):
            qj[i] = self.data.joint(name).qpos[0]
            dqj[i] = self.data.joint(name).qvel[0]
        quat = self.data.qpos[3:7].copy(); omega = self.data.qvel[3:6].copy()
        defaults = np.array([
            -0.1,0,0,0.3,-0.2,0, -0.1,0,0,0.3,-0.2,0, 0,
            0,0,0,0,0,0,0, 0,0,0,0,0,0,0,
        ])
        gravity = get_gravity_orientation(quat)
        dim = 3+1+3+3+self.n_joints*2+self.num_actions
        obs = np.zeros(dim, dtype=np.float32)
        obs[0:3]  = self.cmd * self.cmd_scale
        obs[3:4]  = [self.height_cmd]
        obs[4:7]  = omega * self.ang_vel_scale
        obs[7:10] = gravity
        obs[10:10+self.n_joints] = (qj-defaults)*self.dof_pos_scale
        obs[10+self.n_joints:10+2*self.n_joints] = dqj*self.dof_vel_scale
        obs[10+2*self.n_joints:10+2*self.n_joints+self.num_actions] = self.action
        return obs, dim

    def compute_control(self):
        single_obs, _ = self._compute_observation()
        self.obs_history.append(single_obs)
        full_obs = np.concatenate(list(self.obs_history))
        obs_t = torch.from_numpy(full_obs).float().unsqueeze(0)
        with torch.no_grad():
            self.action = self.policy(obs_t).numpy().flatten()[:self.num_actions]
        target = self.action*self.action_scale + self.default_angles_leg
        tau = np.zeros(12)
        for i in range(12):
            q = self.data.joint(self.joint_names[i]).qpos[0]
            dq = self.data.joint(self.joint_names[i]).qvel[0]
            tau[i] = (target[i]-q)*self.kps[i] - dq*self.kds[i]
        return tau


# ═══════════════════════════════════════════════════════════════
# 速度控制器 — 按键调整速度 + 松键后缓慢衰减
# ═══════════════════════════════════════════════════════════════

class SpeedController:
    """每按一次方向键调整目标速度，松键后几秒内缓慢归零"""

    def __init__(self, squat: SquatController):
        self.squat = squat
        self.fwd  = 0.0   # 当前前进速度
        self.lat  = 0.0   # 当前侧移速度
        self.turn = 0.0   # 当前转向速度

        # 步长
        self.step_fwd  = 0.12
        self.step_turn = 0.25
        self.step_lat  = 0.15

        # 限幅
        self.max_fwd  = 0.6
        self.max_back = -0.3
        self.max_turn = 1.0
        self.max_lat  = 0.3

        # 衰减（松键后速度逐渐归零）
        self.decay_rate = 0.94       # 每步衰减因子（越大越慢）
        self.hold_timer = 0.0         # 记录最后一次按键时间

    def adjust(self, keycode):
        """处理一次按键"""
        self.hold_timer = time.time()

        if keycode == 265:    # ↑ 加速前进
            self.fwd = min(self.fwd + self.step_fwd, self.max_fwd)
            print(f"  前进加速 → fwd={self.fwd:+.2f}")

        elif keycode == 264:  # ↓ 减速/后退
            self.fwd = max(self.fwd - self.step_fwd, self.max_back)
            print(f"  减速/后退 → fwd={self.fwd:+.2f}")

        elif keycode == 263:  # ← 左转
            self.turn = min(self.turn + self.step_turn, self.max_turn)
            print(f"  左转 → turn={self.turn:+.2f}")

        elif keycode == 262:  # → 右转
            self.turn = max(self.turn - self.step_turn, -self.max_turn)
            print(f"  右转 → turn={self.turn:+.2f}")

        elif keycode == 65:   # A 左移
            self.lat = min(self.lat + self.step_lat, self.max_lat)
        elif keycode == 68:   # D 右移
            self.lat = max(self.lat - self.step_lat, -self.max_lat)

        elif keycode == 82:   # R 全部归零
            self.fwd = 0.0; self.lat = 0.0; self.turn = 0.0
            print("  [停止] 速度归零")

        self._apply()

    def decay(self):
        """如果超过 0.5s 没按键，缓慢衰减速度"""
        if time.time() - self.hold_timer > 0.5:
            if abs(self.fwd) > 0.02 or abs(self.lat) > 0.02 or abs(self.turn) > 0.03:
                self.fwd  *= self.decay_rate
                self.lat  *= self.decay_rate
                self.turn *= self.decay_rate
                if abs(self.fwd)  < 0.02: self.fwd  = 0.0
                if abs(self.lat)  < 0.02: self.lat  = 0.0
                if abs(self.turn) < 0.03: self.turn = 0.0
                self._apply()

    def _apply(self):
        self.squat.set_cmd(self.fwd, self.lat, self.turn)

    def status(self):
        return f"fwd:{self.fwd:+.2f} lat:{self.lat:+.2f} turn:{self.turn:+.2f}"


# ═══════════════════════════════════════════════════════════════
# 主函数
# ═══════════════════════════════════════════════════════════════

def main():
    config_path = os.path.join(REPO_ROOT, "deploy", "config", "g1_53.yaml")
    with open(config_path) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    model = mujoco.MjModel.from_xml_path(SCENE_PATH)
    data = mujoco.MjData(model)
    model.opt.timestep = config["simulation_dt"]
    sim_dt = config["simulation_dt"]
    print(f"模型: {model.nu}DOF  dt={sim_dt}")

    squat = SquatController(model, data, config)
    squat.start()
    spd = SpeedController(squat)

    default_angles = np.array(config["default_angles"])
    kps = np.array(config["kps"]); kds = np.array(config["kds"])
    WAIST  = [12,13,14]
    L_ARM  = list(range(15,22)); R_ARM  = list(range(34,41))
    L_HAND = list(range(22,34)); R_HAND = list(range(41,53))

    paused = False

    # ── 键盘回调（MuJoCo viewer，press 触发） ──
    def key_cb(keycode):
        nonlocal paused

        if keycode == 80:    # P 暂停
            paused = not paused
            print(f"[{'PAUSED' if paused else 'RUNNING'}]")
            return
        if keycode == 259:   # Backspace 重置
            mujoco.mj_resetData(model, data)
            mujoco.mj_forward(model, data)
            squat.start()
            spd.fwd = 0.0; spd.lat = 0.0; spd.turn = 0.0
            print("[RESET]")
            return
        if keycode == 32:    # 空格 下蹲
            squat.toggle_squat()
            return

        spd.adjust(keycode)

    # ── 启动 ──
    viewer = mujoco.viewer.launch_passive(
        model, data, key_callback=key_cb,
        show_left_ui=True, show_right_ui=True,
    )

    print("=" * 55)
    print("  G1 53DOF 键盘行走 (速度调节模式)")
    print("  ↑加速前进  ↓减速/后退  ←左转  →右转")
    print("  A/D侧移  P暂停 Backspace重置  R归零 空格下蹲")
    print("  每次按键调整速度 | 松键0.5s后缓慢衰减")
    print("=" * 55)
    print("[RUNNING]")

    step = 0; last_print = time.time()

    try:
        while viewer.is_running():
            t0 = time.time()

            # 衰减
            spd.decay()

            if not paused:
                tau = np.zeros(model.nu)
                tau[:12] = squat.compute_control()

                for i in WAIST:
                    q = data.qpos[7+i]; dq = data.qvel[6+i]
                    tau[i] = (default_angles[i]-q)*kps[i] - dq*kds[i]

                for idxs in [L_ARM, R_ARM, L_HAND, R_HAND]:
                    for i in idxs:
                        if i < model.nu:
                            q = data.qpos[7+i]; dq = data.qvel[6+i]
                            kp = kps[i] if i < len(kps) else 10.0
                            kd = kds[i] if i < len(kds) else 2.0
                            tau[i] = (default_angles[i]-q)*kp - dq*kd

                data.ctrl[:] = tau
                mujoco.mj_step(model, data)

            viewer.sync()
            elapsed = time.time() - t0
            if elapsed < sim_dt:
                time.sleep(sim_dt - elapsed)

            step += 1
            if time.time() - last_print > 2.0:
                h = data.qpos[2]
                state = "PAUSED" if paused else "RUN"
                print(f"[{state}] {step//500:.0f}s | {spd.status()} | 高度:{h:.3f}m")
                last_print = time.time()

    except KeyboardInterrupt:
        print("\nCtrl+C 退出")
    finally:
        viewer.close()
        print("结束")


if __name__ == "__main__":
    main()
