# BadmintonLab 羽毛球强化学习大作业

在 Booster T1 羽毛球环境中训练共享策略，并导出自对弈和对战两套 TorchScript 策略。仓库包含训练补丁、发球分析与导出代码、接球课程、恢复策略以及换边评测脚本。运行所需的模型权重、发球模板张量和实验数据需自行准备或生成。

## 最终版本是怎么得到的

| 阶段 | 做法 | 对最终版本的影响 |
| --- | --- | --- |
| 共享策略 PPO | 基线训练后加入击球、发球和击球后站姿奖励，筛选初始站位，再按比赛步长继续训练 | 第 1055 轮的 `stance_1055` 用作自对弈版，也作为对战版的发球底座 |
| 发球迁移 | 诊断出原发球动作会随对手观测变化。用成功发球时的对手观测按球高拟合中位数模板，仅在本方静止落球阶段应用 | 首个对战版 `serve_posture` 替换观测 `[16:42]`，最终版改用替换 `[11:42]` 的 `serve_opponent` |
| 接球与恢复 | 逐步从设计来球过渡到实时来球，加入步态、跨身体拦截和实测轨迹回放。击球后的恢复残差单独训练 | 接球分支取 `cross_replay_0588`，恢复分支取 `learned_recovery` |
| 最终组合 | 对手开球或球朝本方飞行时切到接球分支。击球后球向球网离开时，按球的位置逐步混入恢复动作 | 得到 `duel_frozen_recovery`。这一步只组合已有策略，没有继续更新 PPO 权重 |

| 版本 | 观测 → 动作 | 提交配置 |
| --- | --- | --- |
| 自对弈 `stance_1055` | 120 → 23 | `outputs/submission/selfplay/player_cfg.py` |
| 对战 `duel_frozen_recovery` | 126 → 23 | `outputs/submission/duel/player_cfg.py` |

对战版在标准 120 维观测末尾追加 6 维，分别是球相对本方拍面甜点的位置和该甜点的线速度，均表达在本方机器人根坐标系。两版采用同一套初始位姿范围。

## 环境

课程环境使用 Python 3.11、[Isaac Lab 2.3.2](https://github.com/isaac-sim/IsaacLab/releases/tag/v2.3.2)、Isaac Sim 5.1.0 和 PyTorch 2.7。训练另需 `rsl-rl-lib==3.1.2`、`tensordict==0.8.3`。仅生成配置需要 Python 3.11，导出已有策略可在 CPU 上用 PyTorch 执行。

以下命令从本仓库根目录运行。训练、评测对应课程仓库的不同分支，用各自的环境安装同名 Python 包。[课程上游 BadmintonLab-Game](https://github.com/ailab-pku/BadmintonLab-Game)

```bash
git clone --branch play https://github.com/ailab-pku/BadmintonLab-Game.git ../badminton-play
git -C ../badminton-play checkout a5e078046324843b73b57a2b2f9d7f52a4ed469c
python -m pip install -e ../badminton-play/source/badmintonlab_game
mkdir -p local outputs
```

## 生成两套比赛文件

```bash
python scripts/make_player_configs.py \
  ../badminton-play/source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/player0_cfg.py \
  outputs/submission
```

自对弈用已有的 `stance_1055` TorchScript，或按[训练说明](training/README.md)训练后导出。将其放入 `outputs/submission/selfplay/policy.pt`，与生成的配置配套使用。

对战版需要先生成发球模板。下面假设 `local/stance_1055.pt` 是本地已有的 120 维自对弈策略。

```bash
python scripts/matchups.py make outputs/fit-pairs.json \
  --candidate stance1055 local/stance_1055.pt 120 \
  --stance configs/stance_1055.json --self-play
python scripts/collect_opening_profile.py --headless --device cuda:0 \
  --pairs outputs/fit-pairs.json --num_envs 32 --seed 41017 --output outputs/fit
python scripts/serve_profile_policy.py \
  local/stance_1055.pt outputs/fit/opening_profile.pt outputs/serve
```

指定已导出的 126 维接球策略和 120 维恢复策略。示例使用最终组合的模型名。历史发球模板和这些检查点需在本地自备，重新采样和训练可能得到不同策略。

```bash
python scripts/duel_adjust.py \
  outputs/serve/serve_opponent.pt local/cross_replay_0588.pt \
  local/learned_recovery.pt outputs/fit/opening_profile.pt \
  outputs/submission/duel/policy.pt
```

需要用官方的 `play.py` 或 `render.py` 时，按课程的 `play` 分支说明接入每方对应的 `player_cfg.py`。正半场需要镜像初始位姿并将资产和动作引用切换到第二方。下文的评测脚本直接在原始 `play` 观测上补齐所需维度，无需替换上游配置。

## 换边复测

下面将最终对战版和先前的发球版与同一个标准观测对手各测两侧。可追加多组 `--opponent 名称 路径 维度`。示例中每个策略合计打 32 回合。

```bash
python scripts/matchups.py make outputs/duel-pairs.json \
  --candidate final outputs/submission/duel/policy.pt 126 \
  --candidate serve_posture outputs/serve/serve_posture.pt 120 \
  --opponent sample ../badminton-play/model_test.pt 120 \
  --stance configs/stance_1055.json
python scripts/measure_match.py --headless --plain-floor --device cuda:0 \
  --pairs outputs/duel-pairs.json --num_envs 4 --num_rallies 4 \
  --seed 99371 --output outputs/duel-99371
python scripts/matchups.py summarize outputs/duel-pairs.json outputs/duel-99371
```

自对弈可直接将上一步生成的 `outputs/fit-pairs.json` 交给 `measure_match.py`，以新的种子运行完整回合。脚本为每对组合生成 `rallies.csv` 和 `summary.json`，可记录合法触球、发球和回球过网，以及击球后 0.6 秒内的失稳步数。聚合脚本会检查每组是否完整打满。评测沿用官方发球高度、出界、下网和二次击球判定，物理步长为 1 ms，控制频率为 50 Hz。

### 决赛前的复测记录

四个对手，双方换边，用种子 `99371` 和 `81723` 复测。发球过网率以该策略的发球机会为分母。下表汇总当时两轮评测，复跑相同对局需要当时的检查点和对手配置。

| 策略 | 获胜回合 | 发球过网 | 回球过网 |
| --- | ---: | ---: | ---: |
| 首个对战版 `serve_posture` | 156/224（69.6%） | 96/114（84.2%） | 0 |
| 最终对战版 `duel_frozen_recovery` | 173/224（77.2%） | 103/108（95.4%） | 0 |

两轮留出复测支持用最终组合提高发球过网率和对战胜率。接球分支能否提高回球过网率仍待验证。自对弈最终保留原版，早期一组 96 回合自对弈中发球过网 88 次。

## 代码入口

| 任务 | 入口 |
| --- | --- |
| 自对弈训练、奖励塑形与站位续训 | [训练说明](training/README.md)、`training/course-training.patch` |
| PPO 检查点转 TorchScript | `scripts/export_course_policy.py` |
| 采集发球模板与导出发球策略 | `scripts/collect_opening_profile.py`、`scripts/serve_profile_policy.py` |
| 收拍和击球后恢复训练 | `scripts/guarded_recovery_search.py`、`scripts/train_guarded_head.py` |
| 接球课程、脚步和实测来球回放 | `scripts/train_return_curriculum.py`、`scripts/train_return_strike.py`、`scripts/train_receive_motion.py`、`scripts/train_return_replay.py` |
| 合成对战策略和生成两版配置 | `scripts/duel_adjust.py`、`scripts/make_player_configs.py` |
| 换边生成、实测和汇总 | `scripts/matchups.py`、`scripts/measure_match.py` |
