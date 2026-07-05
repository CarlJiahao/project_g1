"""列出 G1 29DOF 全部关节名称和位置索引"""
import mujoco
from pathlib import Path

xml = Path(
    "/mnt/e/wsl_all_projects/g1_robot/project_g1/repos/unitree_rl_gym/"
    "resources/robots/g1_description/g1_29dof.xml"
)
model = mujoco.MjModel.from_xml_path(str(xml))
data = mujoco.MjData(model)

print(f"总自由度: {model.nq}, 执行器: {model.nu}")
print(f"qpos0 长度: {len(model.qpos0) if model.qpos0 is not None else 0}")
print()

for i in range(model.nq):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
    if name:
        qpos_idx = model.jnt_qposadr[i]
        default = model.qpos0[qpos_idx] if model.qpos0 is not None else "N/A"
        current = data.qpos[qpos_idx]
        print(f"  [{i:2d}] {name:35s}  qpos={current:+8.4f}  default={default}")
