# BadmintonLab 自对弈策略

本项目在 Booster T1 羽毛球环境中用共享策略做 PPO 自对弈。最终自对弈版采用 `stance_1055`，输入 120 维观测，输出 23 维关节动作。两侧机器人共用同一个 TorchScript 策略，初始站位按半场镜像。仓库提供训练补丁、导出代码和评测脚本，权重需自行训练或准备。

## 快速开始

在同一个 Bash 终端里按顺序执行。以下命令面向 Linux x86-64，需要 Git、Python 3.11 和支持 Isaac Sim 5.1.0 的 NVIDIA RTX GPU 与驱动。[Isaac Sim 系统要求](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)

### 克隆并安装环境

```bash
git clone https://github.com/insomniapku/badminton-rl-course.git
cd badminton-rl-course

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "isaaclab[isaacsim,all]==2.3.2" "isaacsim[all,extscache]==5.1.0" \
  --extra-index-url https://pypi.nvidia.com
python -m pip install "torch==2.7.0+cu128" "torchvision==0.22.0+cu128" \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install "rsl-rl-lib==3.1.2" "tensordict==0.8.3" tensorboard
python -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__)'
```

首次启动模拟器时按官方提示完成许可步骤。如果服务器无法访问 NVIDIA 资产服务，先准备本地 5.1.0 资产包，再用 `export ISAACSIM_ASSET_ROOT=/path/to/isaac-assets` 指向包含 `Isaac/Environments/Grid/default_environment.usd` 的资产根目录。[安装与本地资产说明](training/README.md#安装环境)

### 准备课程训练分支并启动训练

```bash
git clone --branch main https://github.com/ailab-pku/BadmintonLab-Game.git ../badminton-train
git -C ../badminton-train checkout --detach c5528bf3c976a58a8d4c7c6ce89977e373dc028e
git -C ../badminton-train apply "$PWD/training/course-training.patch"
PACKAGE=../badminton-train/source/badmintonlab_game/badmintonlab_game
cp scripts/initial_stance.py "$PACKAGE/initial_stance.py"
cp training/course_recipe.py "$PACKAGE/tasks/manager_based/badmintonlab_game/course_recipe.py"
python -m pip install -e ../badminton-train/source/badmintonlab_game

bash training/train_selfplay.sh ../badminton-train
```

统一脚本从随机初始化开始，依次跑完五个训练阶段、接上指定检查点，并导出 `local/stance_1055.pt`。[统一训练脚本](training/train_selfplay.sh)

### 生成自对弈材料

训练完成后切换到课程的 `play` 分支。下面的安装命令会切换同名课程包到评测源码。

```bash
git clone --branch play https://github.com/ailab-pku/BadmintonLab-Game.git ../badminton-play
git -C ../badminton-play checkout --detach a5e078046324843b73b57a2b2f9d7f52a4ed469c
python -m pip install -e ../badminton-play/source/badmintonlab_game
MODEL=local/stance_1055.pt  # 若训练时使用了 --smoke，改为 local/stance_smoke.pt

python scripts/make_player_configs.py \
  ../badminton-play/source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/player0_cfg.py \
  outputs/submission
cp "$MODEL" outputs/submission/selfplay/policy.pt
```

`outputs/submission/selfplay/` 中的 `player_cfg.py` 和 `policy.pt` 配套使用。

### 运行自对弈

```bash
python scripts/matchups.py make outputs/selfplay-pairs.json \
  --candidate selfplay outputs/submission/selfplay/policy.pt 120 \
  --stance configs/stance_1055.json --self-play
KIT_ARGS=()
if [[ -n ${ISAACSIM_ASSET_ROOT:-} ]]; then
  KIT_ARGS=(--kit_args "--/persistent/isaac/asset_root/cloud=$ISAACSIM_ASSET_ROOT --/persistent/isaac/asset_root/default=$ISAACSIM_ASSET_ROOT")
fi
python scripts/measure_match.py --headless --plain-floor --device cuda:0 \
  --pairs outputs/selfplay-pairs.json --num_envs 12 --num_rallies 8 \
  --seed 42 --output outputs/selfplay-42 "${KIT_ARGS[@]}"
python scripts/matchups.py summarize outputs/selfplay-pairs.json outputs/selfplay-42
```

示例运行 96 回合，在 `outputs/selfplay-42/` 保存逐回合记录和统计，包括发球过网次数、合法触球和击球后 0.6 秒内的失稳步数。需要回到训练时，重新执行 `python -m pip install -e ../badminton-train/source/badmintonlab_game`。

## `stance_1055` 的训练过程

五个阶段都调用课程仓库的 `scripts/rsl_rl/train.py`。应用本仓库的补丁后，训练入口按 `--recipe` 选择训练配置并处理续训。[课程训练入口](https://github.com/ailab-pku/BadmintonLab-Game/blob/c5528bf3c976a58a8d4c7c6ce89977e373dc028e/scripts/rsl_rl/train.py) · [训练入口补丁](training/course-training.patch#L17)

| 阶段 | 做法 | 对应代码 | 后续使用的检查点 |
| --- | --- | --- | --- |
| 基线 `baseline` | 从随机初始化开始，训练 500 轮共享策略 PPO | [启动参数](training/train_selfplay.sh#L57) · [课程 PPO 配置](https://github.com/ailab-pku/BadmintonLab-Game/blob/c5528bf3c976a58a8d4c7c6ce89977e373dc028e/source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/agents/rsl_rl_ppo_cfg.py) | `model_499.pt` |
| 奖励塑形 `shaped` | 续训 240 轮，调整站姿、移动和击球相关奖励 | [启动参数](training/train_selfplay.sh#L58) · [奖励配置](training/course_recipe.py#L159-L164) | `model_738.pt` |
| 出球微调 `stroke` | 续训 180 轮，提高过网奖励并加入出球速度奖励 | [启动参数](training/train_selfplay.sh#L59) · [出球奖励配置](training/course_recipe.py#L165-L172) | `model_917.pt` |
| 发球与恢复 `serve_recovery` | 续训 260 轮，提高过网奖励，加入发球轨迹和击球后恢复奖励 | [启动参数](training/train_selfplay.sh#L60) · [发球与恢复奖励配置](training/course_recipe.py#L173-L182) | `model_1000.pt` |
| 站位与比赛步长 `serve_recovery_match` | 用选定的站位和 1 ms 物理步长续训 56 轮，开始时将探索标准差缩放为原来的 0.68 | [启动参数](training/train_selfplay.sh#L61-L62) · [站位配置](configs/stance_1055.json) · [站位镜像](scripts/initial_stance.py) · [步长与续训实现](training/course-training.patch#L70-L116) | `model_1055.pt` |

恢复阶段接给下一段的是中途保存的 `model_1000.pt`。最终选版主要看发球过网和击球后的稳定性。

## 导出与评测代码

| 步骤 | 对应代码 | 作用 |
| --- | --- | --- |
| 导出策略 | [`scripts/export_course_policy.py`](scripts/export_course_policy.py#L57) | 统一训练脚本在最后调用它。它从 `model_1055.pt` 导出 TorchScript，保留观测归一化并检查输出。 |
| 生成配置 | [`scripts/make_player_configs.py`](scripts/make_player_configs.py#L45) | 将所选站位写入课程模板，生成自对弈用的 `player_cfg.py`。 |
| 生成自对弈对局 | [`scripts/matchups.py make`](scripts/matchups.py#L16) | 将同一个 120 维策略分配给球场两侧，并写入站位配置。 |
| 运行自对弈 | [`scripts/measure_match.py`](scripts/measure_match.py#L187) | 在官方 `play` 环境推进回合，输出逐回合记录和统计。 |
| 汇总结果 | [`scripts/matchups.py summarize`](scripts/matchups.py#L49) | 检查是否打满回合，并汇总两侧的发球过网、合法触球和失稳步数等指标。 |
