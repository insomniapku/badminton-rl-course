# 训练流程

以下命令使用 Bash 和 Isaac Lab 的 Python 环境。用 `local/` 保存自备输入，用 `outputs/` 保存导出和评测结果。PPO 检查点与比赛使用的 TorchScript 模型是两种不同格式。

## 共享 PPO 与站位续训

在本仓库根目录准备课程训练分支。补丁接入奖励塑形、兼容 RSL-RL 3.1.2 的运行配置、初始站位和按比赛步长训练的开关。它只用于训练分支，正式复测使用独立的 `play` 分支。

```bash
PROJECT="$PWD"
git clone --branch main https://github.com/ailab-pku/BadmintonLab-Game.git ../badminton-train
git -C ../badminton-train checkout c5528bf3c976a58a8d4c7c6ce89977e373dc028e
TRAIN="$(cd ../badminton-train && pwd)"
PACKAGE="$TRAIN/source/badmintonlab_game/badmintonlab_game"
git -C "$TRAIN" apply "$PROJECT/training/course-training.patch"
cp "$PROJECT/scripts/initial_stance.py" "$PACKAGE/initial_stance.py"
cp "$PROJECT/training/course_recipe.py" "$PACKAGE/tasks/manager_based/badmintonlab_game/course_recipe.py"
python -m pip install "rsl-rl-lib==3.1.2" "tensordict==0.8.3"
python -m pip install -e "$TRAIN/source/badmintonlab_game"
mkdir -p "$PROJECT/local"
cd "$TRAIN"
```

先运行基线。后续命令里的环境变量设为各次训练日志中对应检查点的绝对路径。

```bash
python scripts/rsl_rl/train.py --headless --plain-floor --recipe baseline \
  --num_envs 1024 --max_iterations 500 --save_interval 100 --seed 42 --run_name baseline-500

# BASE_CKPT = 基线第 499 轮检查点
python scripts/rsl_rl/train.py --headless --plain-floor --recipe shaped \
  --num_envs 1024 --max_iterations 240 --save_interval 60 --seed 42 --run_name shaped-240 \
  --resume --checkpoint "$BASE_CKPT"

# SHAPED_CKPT = 塑形后第 738 轮检查点
python scripts/rsl_rl/train.py --headless --plain-floor --recipe stroke \
  --num_envs 1024 --max_iterations 180 --save_interval 45 --seed 42 --run_name stroke-180 \
  --resume --checkpoint "$SHAPED_CKPT"

# STROKE_CKPT = 出球微调后第 917 轮检查点
python scripts/rsl_rl/train.py --headless --plain-floor --recipe serve_recovery \
  --num_envs 1024 --max_iterations 260 --save_interval 40 --seed 121 --run_name recovery-260 \
  --resume --checkpoint "$STROKE_CKPT"

# RECOVERY_CKPT = 上一步选出的第 1000 轮检查点
python scripts/rsl_rl/train.py --headless --plain-floor --recipe serve_recovery_match \
  --stance-profile "$PROJECT/configs/stance_1055.json" \
  --num_envs 512 --max_iterations 56 --save_interval 20 --seed 431 --run_name stance-56 \
  --resume --checkpoint "$RECOVERY_CKPT" --resume-noise-scale 0.68

# STANCE_CKPT = 上一步的 model_1055.pt
python "$PROJECT/scripts/export_course_policy.py" export "$STANCE_CKPT" "$PROJECT/local/stance_1055.pt"
python "$PROJECT/scripts/export_course_policy.py" check "$PROJECT/local/stance_1055.pt"
```

`--max_iterations` 是本次追加的 PPO 轮数。检查点编号和策略表现可能随软硬件环境及随机性变化。早期也从第 738 轮检查点试过一条 40 轮 `match` 分支，最终自对弈沿用上面这条 `stroke → serve_recovery → serve_recovery_match` 路线。

## 准备对战训练输入

回到本项目根目录，切到只安装了课程 `play` 分支的仿真环境，并先完成主 README 的[发球模板采集](../README.md#生成两套比赛文件)。下列命令读取官方动作关节顺序和发球落点。

```bash
python scripts/measure_match.py --headless --plain-floor --device cuda:0 \
  --pairs outputs/fit-pairs.json --describe-layout --num_envs 2 --output outputs/layout.json
```

### 击球后恢复

从基础策略导出一个仅在球离拍后混入中性姿势的候选。历史恢复策略在 `neutral_soft__shoulder_m18` 候选上继续训练了一个小的 PPO 残差。下面给出该分支的训练入口，`--iterations` 与 `--strength` 可以作为独立实验参数。

```bash
python scripts/guarded_recovery_search.py outputs/guarded local/stance_1055.pt \
  ../badminton-play/model_test.pt configs/stance_1055.json outputs/layout.json \
  --parameters configs/recovery_parent.json

GUARDED=outputs/guarded/neutral_soft__shoulder_m18.pt
OPPONENT=../badminton-play/model_test.pt
python scripts/matchups.py make outputs/recovery-pairs.json \
  --candidate guarded "$GUARDED" 120 --opponent sample "$OPPONENT" 120 \
  --stance configs/stance_1055.json
python scripts/train_guarded_head.py --guarded-model "$GUARDED" --opponent-model "$OPPONENT" \
  --pairs outputs/recovery-pairs.json --headless --plain-floor --device cuda:0 \
  --num_envs 48 --iterations 60 --strength 0.65 --output outputs/recovery
```

输出 `outputs/recovery/learned_recovery.pt`，供最终导出使用。

### 接球课程与实测轨迹回放

接球策略从设计来球、挥拍课程开始，再引入步态先验和实测来球。历史版本还使用本地备用的 120 维接球准备策略 `support.pt` 和 T1 步态策略；训练代码需要提供形状兼容的本地先验。步态接口由 `scripts/receive_motion_actor.py::gait_observation` 和输出的 12 维腿部动作定义。`train_receive_motion.py` 在这个先验上训练朝拦截点移动的策略，最终组合使用了第 120 轮导出。

```bash
python scripts/train_receive_motion.py --vendor local/t1_gait.pt \
  --layout outputs/layout.json --updates 120 --pairs outputs/fit-pairs.json \
  --headless --device cuda:0 --num_envs 48 --output outputs/motion
python scripts/learn_racket_geometry.py ../badminton-play/robots/T1/T1_23dof.urdf outputs/racket-inverse.pt

RETURN_ARGS=(--serve outputs/serve/serve_posture.pt --ready local/support.pt
  --profile outputs/fit/opening_profile.pt --pairs outputs/fit-pairs.json
  --headless --device cuda:0 --num_envs 72 --num_rallies 1)

python scripts/train_return_curriculum.py "${RETURN_ARGS[@]}" \
  --updates 248 --output outputs/curriculum
python scripts/train_return_strike.py "${RETURN_ARGS[@]}" \
  --resume-state outputs/curriculum/resume.pt --updates 308 --output outputs/strike
```

用主 README 的换边评测命令加上 `--audit-flight` 记录来球。将包含多个 `*_p0/rallies.csv`、`*_p1/rallies.csv` 的结果目录传给 `--shots-from`。回放阶段至少需要 12 个通过位置和速度筛选的不同来球轨迹。组局时应保留接球策略在文件夹名末尾标识的半场。

```bash
MOTION_ARGS=(--motion outputs/motion/motion_0120.pt --motion-layout outputs/layout.json
  --other-serve outputs/serve/serve_opponent.pt)

python scripts/train_return_replay.py "${RETURN_ARGS[@]}" "${MOTION_ARGS[@]}" \
  --shots-from outputs/arrivals-a outputs/arrivals-b \
  --resume-state outputs/strike/resume.pt --updates 448 --output outputs/replay
python scripts/train_return_replay.py "${RETURN_ARGS[@]}" "${MOTION_ARGS[@]}" \
  --shots-from outputs/arrivals-a outputs/arrivals-b \
  --racket-inverse outputs/racket-inverse.pt --style-start 448 \
  --replay-ready-x -2.36 --replay-ready-y 0.12 --seed 71419 \
  --resume-state outputs/replay/resume.pt --updates 588 --output outputs/cross-replay
```

`--updates` 是累计 PPO 轮数，`--resume-state` 是训练用状态文件。把 `outputs/cross-replay/receive_0588.pt` 作为对战组合的接球输入。以上流程可以用自行采集的来球重做。历史组合对应的先验、随机状态和回放数据需另行保留，才能追溯到原检查点。
