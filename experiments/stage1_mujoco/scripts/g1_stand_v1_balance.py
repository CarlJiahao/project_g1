"""PD 站立 + 键盘交互调参"""
import mujoco
import mujoco.viewer
import numpy as np
import time
from pathlib import Path
import os

g1_dir = Path(
    "/mnt/e/wsl_all_projects/g1_robot/project_g1/repos/unitree_rl_gym/"
    "resources/robots/g1_description"
)
os.chdir(str(g1_dir))
model = mujoco.MjModel.from_xml_path(str(g1_dir / "g1_29dof.xml"))
data = mujoco.MjData(model)

# ===== 可调参数（放在可变容器里，键盘回调修改） =====
params = {
    "balance_kp": 1.5,
    "kp_leg": 150.0,
    "kd_leg": 5.0,
    "kp_other": 40.0,
    "kd_other": 3.0,
    "elbow_target": 0.0,   # 肘目标角度
    "paused": False,
}
# 存初始状态用于 reset
qpos0 = data.qpos.copy()
ctrl0 = data.ctrl.copy()

target_qpos = np.zeros(model.nu)

# ===== 键盘回调 =====
GLFW_KEY_UP    = 265
GLFW_KEY_DOWN  = 264
GLFW_KEY_LEFT  = 263
GLFW_KEY_RIGHT = 262
GLFW_KEY_R     = 82
GLFW_KEY_P     = 80
GLFW_KEY_H     = 72
GLFW_KEY_Q     = 81
GLFW_KEY_E     = 69

def on_key(keycode):
    p = params
    if keycode == GLFW_KEY_UP:
        p["balance_kp"] = round(p["balance_kp"] + 0.1, 1)
        print(f"  balance_kp ↑ = {p['balance_kp']}")
    elif keycode == GLFW_KEY_DOWN:
        p["balance_kp"] = round(max(0, p["balance_kp"] - 0.1), 1)
        print(f"  balance_kp ↓ = {p['balance_kp']}")
    elif keycode == GLFW_KEY_RIGHT:
        p["kp_leg"] += 10
        print(f"  kp_leg ↑ = {p['kp_leg']}")
    elif keycode == GLFW_KEY_LEFT:
        p["kp_leg"] = max(10, p["kp_leg"] - 10)
        print(f"  kp_leg ↓ = {p['kp_leg']}")
    elif keycode == GLFW_KEY_E:
        p["elbow_target"] = round(p["elbow_target"] - 0.1, 1)
        print(f"  肘目标 ↓ = {p['elbow_target']}")
    elif keycode == GLFW_KEY_Q:
        p["elbow_target"] = round(p["elbow_target"] + 0.1, 1)
        print(f"  肘目标 ↑ = {p['elbow_target']}")
    elif keycode == GLFW_KEY_P:
        p["paused"] = not p["paused"]
        print(f"  {'⏸ 暂停' if p['paused'] else '▶ 运行'}")
    elif keycode == GLFW_KEY_R:
        data.qpos[:] = qpos0
        data.qvel[:] = 0
        data.ctrl[:] = 0
        print("  ↺ 已重置")
    elif keycode == GLFW_KEY_H:
        print("=" * 50)
        print("  键盘控制:")
        print("  ↑↓   调整 balance_kp")
        print("  ←→   调整 kp_leg")
        print("  Q/E  调整肘关节角度")
        print("  P    暂停/继续")
        print("  R    重置机器人")
        print("  H    显示此帮助")
        print("  左侧面板可调速度/暂停")
        print("=" * 50)

# ===== PD 增益匹配 =====
def get_gain(name):
    if name is None:
        return params["kp_other"], params["kd_other"]
    if any(k in name for k in ["hip", "knee", "ankle"]):
        return params["kp_leg"], params["kd_leg"]
    if "wrist" in name:
        return 200.0, 3.0   # 轻柔锁定，避免饱和震荡
    return params["kp_other"], params["kd_other"]

kp_arr = np.zeros(model.nu)
kd_arr = np.zeros(model.nu)
for i in range(model.nu):
    jid = model.actuator_trnid[i][0]
    jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
    kp_arr[i], kd_arr[i] = get_gain(jname)

def quat_to_pitch_roll(q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    r20 = 2 * (x * z - w * y)
    r21 = 2 * (y * z + w * x)
    r22 = 1 - 2 * (x * x + y * y)
    return np.arcsin(-r20), np.arctan2(r21, r22)

print("=" * 50)
print("  G1 PD 站立 — 键盘交互版")
print("  按 H 查看所有快捷键")
print("  左侧面板可拖拽暂停/调速")
print("=" * 50)

# ===== 仿真循环 =====
start_time = time.time()
last_report = 0

with mujoco.viewer.launch_passive(
    model, data, show_left_ui=True, show_right_ui=True,
    key_callback=on_key
) as viewer:
    print("  ✓ 键盘交互已启用")
    # 左侧暂停按钮状态
    try:
        paused_attr = "paused"  # 读 viewer 的暂停标记
    except:
        pass

    while viewer.is_running():
        # 左侧面板暂停按钮
        viewer_paused = getattr(viewer, "paused", False)

        # ---- 键盘可调的增益实时重算 ----
        bp = params["balance_kp"]

        # ---- 更新肘关节目标 ----
        target_qpos[18] = params["elbow_target"]
        target_qpos[25] = params["elbow_target"]

        if not params["paused"] and not viewer_paused:
            pitch, roll = quat_to_pitch_roll(data.qpos[3:7])

            for i in range(model.nu):
                jid = model.actuator_trnid[i][0]
                jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
                if "wrist" in (jname or ""):
                    data.ctrl[i] = 0.0
                    continue
                qpos_idx = model.jnt_qposadr[jid]
                qvel_idx = model.jnt_dofadr[jid]

                target = target_qpos[i]
                if "ankle_pitch" in (jname or ""):
                    target += bp * pitch
                if "ankle_roll" in (jname or ""):
                    target += bp * roll

                error = target - data.qpos[qpos_idx]
                data.ctrl[i] = kp_arr[i] * error - kd_arr[i] * data.qvel[qvel_idx]

            mujoco.mj_step(model, data)

        viewer.sync()

        elapsed = time.time() - start_time
        if int(elapsed) > last_report and int(elapsed) % 10 == 0:
            z = data.qpos[2]
            print(f"  [{elapsed:5.0f}s] 高={z:.2f}m  "
                  f"pitch={pitch:+4.2f}  bal_kp={bp:.1f}  "
                  f"肘={params['elbow_target']:+.1f}  "
                  f"{'⏸' if params['paused'] else '▶'}",
                  end="\r")
            last_report = int(elapsed)

        time.sleep(model.opt.timestep * 2)
