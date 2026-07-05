"""PD 站立 — 面板控制版"""
import mujoco
import mujoco.viewer
import numpy as np
from pathlib import Path
import os

g1_dir = Path(
    "/mnt/e/wsl_all_projects/g1_robot/project_g1/repos/unitree_rl_gym/"
    "resources/robots/g1_description"
)
os.chdir(str(g1_dir))
model = mujoco.MjModel.from_xml_path(str(g1_dir / "g1_29dof.xml")) # 加载模型
data = mujoco.MjData(model) # 加载数据

# ===== 控制参数 =====
balance_kp = 1.5
kp_leg = 150.0
kd_leg = 5.0
kp_other = 40.0
kd_other = 3.0
elbow_target = 0.9

target_qpos = np.zeros(model.nu) # 目标关节位置
target_qpos[16] = 0.7    # 左肩侧展 40°
target_qpos[23] = -0.7   # 右肩侧展 40°
target_qpos[18] = elbow_target
target_qpos[25] = elbow_target

def get_gain(name):
    """根据关节名称返回对应的 PD 控制增益 (kp, kd).
    Args:
        name: 关节名称字符串,为 None 时走默认分支.
    Returns:
        (kp, kd) 元组.腿部关节(hip/knee/ankle)使用较大增益,
        腕关节使用较小增益,其余关节使用默认增益.
    """
    if name is None:
        # 未知关节 → 使用默认增益
        return kp_other, kd_other
    if any(k in name for k in ["hip", "knee", "ankle"]):
        # 腿部关节 → 需要更高刚度与阻尼以支撑身体站立
        return kp_leg, kd_leg
    if "wrist" in name:
        # 腕关节 → 固定使用较小增益(避免腕部误动作)
        return 20.0, 3.0
    # 其他关节(肩/肘/腰等) → 使用默认增益
    return kp_other, kd_other

kp_arr = np.zeros(model.nu) # 存储每个关节的 kp 值
kd_arr = np.zeros(model.nu) # 存储每个关节的 kd 值
# 计算每个关节的 PD 增益
for i in range(model.nu):
    jid = model.actuator_trnid[i][0]
    jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
    kp_arr[i], kd_arr[i] = get_gain(jname)

def quat_to_pitch_roll(q):
    """将单位四元数 q=(w,x,y,z) 解算为机体俯仰角 pitch 与横滚角 roll.
    推导思路:
        由四元数对应的旋转矩阵 R 的第 3 行元素 (r20, r21, r22)
        (即 Z 轴在世界系下的分量) 可直接提取姿态角:
            pitch = -asin(r20)
            roll  = atan2(r21, r22)
        这样可以避开偏航角 yaw,直接得到站立平衡控制所需的
        前后/左右倾斜角度,且避免奇异解。
    Args:
        q: 长度为 4 的四元数,顺序为 [w, x, y, z],需已归一化.
    Returns:
        (pitch, roll): 机体的俯仰角与横滚角(弧度).
    """
    w, x, y, z = q[0], q[1], q[2], q[3]
    # 计算旋转矩阵第 3 行 (R[2,0], R[2,1], R[2,2])
    r20 = 2 * (x * z - w * y)
    r21 = 2 * (y * z + w * x)
    r22 = 1 - 2 * (x * x + y * y)
    # 由 Z 轴分量解算 pitch / roll
    return np.arcsin(-r20), np.arctan2(r21, r22)

def controller(model_ptr, data_ptr):
    """MuJoCo 控制回调:为每个执行器计算 PD 力矩,并通过踝关节补偿机体倾斜.
    控制流程:
        1. 由机体四元数 (qpos[3:7]) 解算 pitch / roll 倾斜角
        2. 遍历每个执行器:
            - 腕关节 → 零力矩(释放,避免误动作)
            - 其余关节 → 按目标位置做 PD 控制
            - 踝关节 → 在目标角度上叠加与倾斜角成比例的补偿项,
              使机体前/后、左/右倾斜时踝关节反向发力,从而保持站立平衡
    Args:
        model_ptr: MuJoCo 模型指针(mjModel),本函数未直接使用.
        data_ptr:  MuJoCo 数据指针(mjData),本函数读写 data.qpos/qvel/ctrl.
    """
    # 机体姿态:从根节点四元数提取 pitch(前后)与 roll(左右)
    pitch, roll = quat_to_pitch_roll(data.qpos[3:7])
    for i in range(model.nu):
        # 通过执行器传动 id 反查对应的关节 id 与关节名
        jid = model.actuator_trnid[i][0]
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid)
        # 腕关节:零力矩,不参与 PD 控制
        if "wrist" in (jname or ""):
            data.ctrl[i] = 0.0
            continue
        # 关节在 qpos / qvel 数组中的索引
        qpos_idx = model.jnt_qposadr[jid]
        qvel_idx = model.jnt_dofadr[jid]
        # 默认目标角度(预定义站立姿态)
        target = target_qpos[i]
        # 踝关节俯仰:根据机体前后倾斜叠加补偿,前倾 → 勾脚,后倾 → 绷脚
        if "ankle_pitch" in (jname or ""):
            target += balance_kp * pitch
        # 踝关节横滚:根据机体左右倾斜叠加补偿,向左倾 → 左脚外展/右脚内收
        if "ankle_roll" in (jname or ""):
            target += balance_kp * roll
        # 标准 PD 控制律:tau = kp * (q_target - q) - kd * q_dot
        error = target - data.qpos[qpos_idx]
        data.ctrl[i] = kp_arr[i] * error - kd_arr[i] * data.qvel[qvel_idx]

mujoco.set_mjcb_control(controller) # 设置控制回调函数

print("G1 PD 站立 — 面板暂停/调速可用")

from mujoco.viewer import _launch_internal # 导入私有函数,用于启动 MuJoCo Viewer
_launch_internal( # 启动 MuJoCo Viewer,并传入模型与数据
    model, data,
    run_physics_thread=True,
    show_left_ui=True,
    show_right_ui=True,
)