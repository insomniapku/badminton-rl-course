# BadmintonLab 自对弈策略

本项目在 Booster T1 羽毛球环境中用共享策略做 PPO 自对弈。最终自对弈版采用 `stance_1055`，输入 120 维观测，输出 23 维关节动作。两侧机器人共用同一个 TorchScript 策略，初始站位按半场镜像。仓库提供训练补丁、导出代码和评测脚本，权重需自行训练或准备。

## `stance_1055` 的训练过程

| 阶段 | 做法 | 后续使用的检查点 |
| --- | --- | --- |
| 基线 | 从随机初始化开始，训练 500 轮共享策略 PPO | `model_499.pt` |
| 奖励塑形 | 在基线上续训 240 轮，调整站姿、移动和击球相关奖励 | `model_738.pt` |
| 出球微调 | 续训 180 轮，提高过网奖励并加入出球速度奖励 | `model_917.pt` |
| 发球与恢复 | 续训 260 轮，进一步提高过网奖励，加入发球轨迹和击球后恢复奖励 | `model_1000.pt` |
| 站位与比赛步长 | 筛选初始站位，采用 1 ms 物理步长，把续训开始时的探索标准差缩放为原来的 0.68，追加 56 轮 | `model_1055.pt` |

最终站位见 [`configs/stance_1055.json`](configs/stance_1055.json)。最后一轮筛选主要看发球过网和击球后的稳定性。选中的 `model_1055.pt` 导出时保留策略网络和训练所得的观测归一化，得到 `stance_1055.pt`。

从零开始时，先完成环境安装和训练分支准备，再运行 `bash training/train_selfplay.sh ../badminton-train`。脚本会自动接上五阶段的检查点并导出 `local/stance_1055.pt`。首次跑通环境可加 `--smoke`，在每阶段只训练 2 轮。[安装、训练参数和导出说明](training/README.md)

## 生成自对弈材料

完成训练后，在本仓库根目录和已激活的 Isaac Lab Python 环境运行以下命令。安装 `play` 分支会切换同名课程包到评测源码。以后若要回到训练，重新执行 `python -m pip install -e ../badminton-train/source/badmintonlab_game`。[课程上游 BadmintonLab-Game](https://github.com/ailab-pku/BadmintonLab-Game)

```bash
git clone --branch play https://github.com/ailab-pku/BadmintonLab-Game.git ../badminton-play
git -C ../badminton-play checkout --detach a5e078046324843b73b57a2b2f9d7f52a4ed469c
python -m pip install -e ../badminton-play/source/badmintonlab_game
MODEL=local/stance_1055.pt    # 若前一步使用 --smoke，改为 local/stance_smoke.pt

python scripts/make_player_configs.py \
  ../badminton-play/source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/player0_cfg.py \
  outputs/submission
cp "$MODEL" outputs/submission/selfplay/policy.pt
```

在 `outputs/submission/selfplay/` 中，将生成的 `player_cfg.py` 与训练导出的 `policy.pt` 配套使用。

## 运行自对弈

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

示例运行 96 回合，将逐回合记录和汇总写入 `outputs/selfplay-42/`。两侧共用同一策略，可查看发球过网次数、合法触球以及击球后 0.6 秒内的失稳步数。
