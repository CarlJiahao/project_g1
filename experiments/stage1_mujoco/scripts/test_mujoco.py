"""方块落体 — 验证 MuJoCo 渲染"""
import mujoco
import mujoco.viewer
import time

xml = '''
<mujoco>
  <worldbody>
    <light name="top" pos="0 0 1"/>
    <body name="box" pos="0 0 0.5">
      <freejoint/>
      <geom type="box" size=".1 .1 .1"/>
    </body>
  </worldbody>
</mujoco>
'''
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)

print("方块落体测试, Ctrl+C 退出")

with mujoco.viewer.launch_passive(model, data) as viewer:
    while viewer.is_running():
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(0.01)
