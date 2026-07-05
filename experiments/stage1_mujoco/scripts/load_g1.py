"""加载 G1 29DOF 模型，验证仿真渲染"""
import mujoco
import mujoco.viewer
import time
from pathlib import Path

# 模型路径
model_dir = Path("/mnt/e/wsl_all_projects/g1_robot/project_g1/repos/unitree_rl_gym/resources/robots/g1_description")
xml_path = model_dir / "g1_29dof.xml"

print(f"加载模型: {xml_path}")
print(f"文件存在: {xml_path.exists()}")

model = mujoco.MjModel.from_xml_path(str(xml_path))
data = mujoco.MjData(model)

print(f"自由度: {model.nq}")
print(f"执行器: {model.nu}")
print("按 Ctrl+C 退出")

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(0.01)
        
# from mujoco.viewer import _launch_internal 
# _launch_internal( # 启动 MuJoCo Viewer,并传入模型与数据
#     model, data,
#     run_physics_thread=True,
#     show_left_ui=True,
#     show_right_ui=True,
# )