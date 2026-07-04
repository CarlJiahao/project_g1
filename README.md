# G1 人形机器人二次开发

基于 MuJoCo 的宇树 G1 人形机器人仿真控制与强化学习项目。

## 目录结构

```
project_g1/
├── experiments/                  # 分阶段实验
│   ├── stage1_mujoco/           # 🔵 阶段1：MuJoCo 仿真基础（进行中）
│   │   └── scripts/             #   键盘行走、站立、平衡、关节检测
│   ├── stage2_control/          # 🟡 阶段2：控制算法（待开发）
│   └── stage3_rl/               # 🟢 阶段3：RL 训练（待开发）
├── repos/
│   └── unitree_rl_gym/          # Unitree 官方 RL 训练框架（git submodule）
├── resources/                   # 项目资源文件
├── logs/                        # 训练日志输出
├── venv_g1/                     # Python 虚拟环境
└── README.md
```

## 环境

| 项目 | 配置 |
|------|------|
| 系统 | WSL2 Ubuntu 22.04 (Windows 11) |
| GPU | RTX 4060 8GB, CUDA 13.0 |
| Python | 3.10.x, conda 环境 `g1_sim` |
| 仿真引擎 | MuJoCo 3.10.0 |
| 深度学习 | PyTorch 2.12.1 |
| 渲染后端 | `MUJOCO_GL=egl` |

## 快速开始

```bash
# 激活环境
conda activate g1_sim

# 运行键盘行走（当前主实验）
cd /mnt/e/wsl_all_projects/g1_robot/project_g1
PYTHONPATH=.:repos/unitree_rl_gym python experiments/stage1_mujoco/scripts/g1_keyboard_walk.py
```

## 实验阶段

### 阶段 1 — MuJoCo 基础（进行中）

| 脚本 | 功能 |
|------|------|
| `test_mujoco.py` | MuJoCo 基础测试 |
| `load_g1.py` | G1 模型加载工具 |
| `inspect_joints.py` | 关节定义/限位检测 |
| `g1_stand.py` | PD 站立控制器 |
| `g1_stand_v1_balance.py` | 带平衡的站立控制 |
| `g1_keyboard_walk.py` | 键盘控制行走 |

### 阶段 2 — 控制算法（规划中）

> PD、IK、MPC、WBC 等控制算法实验

### 阶段 3 — RL 训练（规划中）

> 基于 `unitree_rl_gym` 的强化学习训练

## 模型

| 模型 | DOF | 关节分布 |
|------|-----|----------|
| 29DOF | 29 | legs(12) + waist(3) + arms(14)，无灵巧手 |
| 53DOF | 53 | legs(12) + waist(3) + arms(14) + hands(24) |

- **29DOF 模型**：`repos/unitree_rl_gym/resources/robots/g1_description/g1_29dof.xml`
- **53DOF 模型**（参考仓库）：`../github_repos/project_github/robot-unitree-g1/resources/g1/g1_53dof.xml`

## 参考仓库

| 仓库 | 路径 | 说明 |
|------|------|------|
| `unitree_rl_gym` | `repos/unitree_rl_gym/` | Unitree 官方 RL 训练框架（submodule） |
| `robot-unitree-g1` | `../github_repos/project_github/robot-unitree-g1/` | 53DOF 全身控制（中文注释教学） |

## 外部仓库（同一工作区）

```
E:\wsl_all_projects\
├── g1_robot/          ★ 当前项目
├── github_repos/      开源仓库
├── python_study/      Python 学习代码
└── rk3506_embed/      RK3506 嵌入式
```

## 文档

- 📓 **Obsidian 笔记**：`E:\E_ws\Obsidian_notebook\08Unitree_G1_2k\` — 学习路线、环境搭建、踩坑记录
- 📄 **项目进展日志**：`08Unitree_G1_2k/00_规划/00_项目进展日志.md`

## 关键发现

- 29DOF 和 53DOF 的腿部关节索引相同（0-11），waist 也相同（12-14）
- 53DOF 的 RL policy.pt 只控制 12 个腿部关节，理论上可能适配 29DOF，但 observation 维度不同
- `robot-unitree-g1` 无键盘控制，只有文本命令输入，`g1_keyboard_walk.py` 填补了这个空白
- `simulation_dt=0.002, control_decimation=10`（50Hz 控制频率）
