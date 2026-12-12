# 从随机初始化复现自对弈

以下命令在 Linux x86-64 上用 Bash 运行。准备 Python 3.11、可运行 Isaac Sim 5.1.0 的 NVIDIA RTX GPU、匹配的驱动和 Git。完整版训练使用单卡 1024 个并行球场，最后一阶段降到 512 个。先用 4 个球场验证本机安装和各阶段的检查点交接。[Isaac Sim 5.1.0 系统要求](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)

## 安装环境

在本仓库根目录执行。按 Isaac Sim 首次运行提示完成许可步骤后，再启动无窗口训练。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "isaaclab[isaacsim,all]==2.3.2" "isaacsim[all,extscache]==5.1.0" \
  --extra-index-url https://pypi.nvidia.com
python -m pip install "torch==2.7.0+cu128" "torchvision==0.22.0+cu128" \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install "rsl-rl-lib==3.1.2" "tensordict==0.8.3" tensorboard
python -c 'import torch; print(torch.__version__); assert torch.cuda.is_available()'
```

已有同版本的 Isaac Lab Python 环境时，可以直接激活它。[Isaac Lab 2.3.2 安装说明](https://isaac-sim.github.io/IsaacLab/v2.3.2/source/setup/installation/isaaclab_pip_installation.html)

无窗口模式仍需读取 Isaac Sim 的地面 USD。机器能直接访问 NVIDIA 资产端点时可用默认路径。离线机器应先下载 5.1.0 的官方资产包，再执行 `export ISAACSIM_ASSET_ROOT=/绝对路径/到/解压后的资产根目录`。路径中不要有空格，目录下应有 `Isaac/Environments/Grid/default_environment.usd`。训练和后续评测使用同一个资产根目录。[Isaac Sim 本地资源安装说明](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_faq.html)

## 准备课程训练分支

```bash
git clone --branch main https://github.com/ailab-pku/BadmintonLab-Game.git ../badminton-train
git -C ../badminton-train checkout --detach c5528bf3c976a58a8d4c7c6ce89977e373dc028e
git -C ../badminton-train apply "$PWD/training/course-training.patch"
PACKAGE=../badminton-train/source/badmintonlab_game/badmintonlab_game
cp scripts/initial_stance.py "$PACKAGE/initial_stance.py"
cp training/course_recipe.py "$PACKAGE/tasks/manager_based/badmintonlab_game/course_recipe.py"
python -m pip install -e ../badminton-train/source/badmintonlab_game
```

补丁和两份 Python 文件都要装到课程训练分支。训练脚本会在该检出目录中启动环境，读取课程仓库里的 T1 机器人资源。

## 训练与导出

```bash
# 可选的短程验证。每阶段用 4 个球场跑 2 轮，输出 local/stance_smoke.pt。
bash training/train_selfplay.sh ../badminton-train --smoke

# 完整训练。从随机初始化一直跑到 model_1055.pt，输出 local/stance_1055.pt。
bash training/train_selfplay.sh ../badminton-train
```

脚本默认为 `cuda:0`，可用 `DEVICE=cuda:1` 选择其他卡。每次运行创建独立的实验目录，并按下表查找本次实际写出的检查点。在课程训练检出的 `logs/rsl_rl/selfplay_full_*/` 中可以查看各阶段的日志、`params/` 和 PPO 检查点。

| 训练配方 | 球场 | 追加轮数 | 种子 | 保存间隔 | 读取 | 选用 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| `baseline` | 1024 | 500 | 42 | 100 | 随机初始化 | `model_499.pt` |
| `shaped` | 1024 | 240 | 42 | 60 | `model_499.pt` | `model_738.pt` |
| `stroke` | 1024 | 180 | 42 | 45 | `model_738.pt` | `model_917.pt` |
| `serve_recovery` | 1024 | 260 | 121 | 40 | `model_917.pt` | `model_1000.pt` |
| `serve_recovery_match` | 512 | 56 | 431 | 20 | `model_1000.pt` | `model_1055.pt` |

恢复阶段会训练满 260 轮，随后按原实验选择中途保存的 `model_1000.pt`。续训会恢复优化器，RSL-RL 3.1.2 从载入的迭代编号开始计数。最后一段使用 [原实验选定的站位](../configs/stance_1055.json)、1 ms 物理步长和 `--resume-noise-scale 0.68`。脚本复用这些选择，直接导出最后一段产出的 `model_1055.pt`。[RSL-RL 3.1.2 检查点逻辑](https://github.com/leggedrobotics/rsl_rl/blob/v3.1.2/rsl_rl/runners/on_policy_runner.py)

导出器会验证 TorchScript 能对 1、8 和 64 个并行输入给出有限且确定的 23 维动作。训练得到的是同一配方的重训版。GPU、驱动和仿真随机性可能使权重与得分不同于原提交版。

## 接着运行自对弈

生成的模型已放在本仓库的 `local/` 下。从仓库根目录继续执行[生成自对弈材料](../README.md#生成自对弈材料)和[运行自对弈](../README.md#运行自对弈)。只做短程验证时，在生成材料一节把 `MODEL` 设为 `local/stance_smoke.pt`。
